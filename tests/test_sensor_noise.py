"""AddNoise / Digitize / sensor_tail: the noise model on the collated dense sensor."""
import os

import numpy as np
import pytest
import torch

from pimm_data import EventLoader, JAXTPCDataset, collate_fn, noise
from pimm_data.batch_transforms import content_seed
from pimm_data.detector_transforms import AddNoise, Digitize, sensor_tail
from pimm_data.transform import TRANSFORMS

GEOM = {0: dict(n_wires=96, n_ticks=256, pedestal=1843, wire_lengths=np.linspace(0.4, 4.6, 96)),
        2: dict(n_wires=64, n_ticks=256, pedestal=410, wire_lengths=np.full(64, 2.33))}


def _batch(names, seed=0, device='cpu'):
    g = torch.Generator().manual_seed(seed)
    dense = {gid: ((torch.rand(len(names), e['n_wires'], e['n_ticks'], generator=g) > .98)
                   .float() * 30).to(device) for gid, e in GEOM.items()}
    return {'dense': dense, 'name': list(names)}


def _tail(batch):
    return Digitize(geom=GEOM)(AddNoise(geom=GEOM)(batch))


def test_noisy_is_the_model_and_clean_is_untouched():
    b = _batch(['ev0', 'ev1'])
    clean = {g: x.clone() for g, x in b['dense'].items()}
    out = _tail(b)
    ref = {g: x.clone() for g, x in clean.items()}
    noise.add_intrinsic_noise(ref, GEOM, seeds=[content_seed(n) for n in ('ev0', 'ev1')],
                              incoherent=True, coherent=True)
    ref = noise.digitize(ref, {g: GEOM[g]['pedestal'] for g in ref})
    for g in ref:
        assert torch.equal(out['dense'][g], clean[g])
        assert torch.equal(out['noisy'][g], ref[g])
        assert torch.equal(out['noisy'][g], out['noisy'][g].round())        # ADC codes
        assert 1.0 < float((out['noisy'][g] - clean[g]).std()) < 4.0


def test_an_event_gets_its_noise_wherever_it_sits_in_the_batch():
    a = AddNoise(geom=GEOM)(_batch(['ev0', 'ev1'], seed=1))
    b = {'dense': {g: x.flip(0) for g, x in a['dense'].items()}, 'name': ['ev1', 'ev0']}
    b = AddNoise(geom=GEOM)(b)
    for g in GEOM:
        assert torch.equal(a['noisy'][g][0], b['noisy'][g][1])


def test_new_epoch_new_realisation_and_in_place_opt_in():
    t = AddNoise(geom=GEOM, out_key='dense')
    a, b = _batch(['ev0']), _batch(['ev0'])
    clean = a['dense'][0].clone()
    b['_epoch'] = 1
    a, b = t(a), t(b)
    assert 'noisy' not in a and not torch.equal(a['dense'][0], clean)
    assert not torch.equal(a['dense'][0], b['dense'][0])


def test_refuses_a_wrong_geometry():
    bad = _batch(['ev0'])
    bad['dense'][0] = bad['dense'][0][:, :10]
    with pytest.raises(ValueError, match="plane 0"):
        AddNoise(geom=GEOM)(bad)


def test_registered_and_reads_the_packaged_geometry():
    assert TRANSFORMS.get('AddNoise') is AddNoise and TRANSFORMS.get('Digitize') is Digitize
    assert all('wire_lengths' in e and 'pedestal' in e for e in AddNoise().geom.values())
    assert noise.load_series_spectrum() is not None      # the packaged spectrum


def test_sensor_tail_is_the_switch():
    assert [t['type'] for t in sensor_tail()] == ['ToDevice', 'Densify']
    on = sensor_tail(noise=dict(coh_ratio=0.3), device='cpu')
    assert [t['type'] for t in on] == ['ToDevice', 'Densify', 'AddNoise', 'Digitize']
    assert on[2]['out_key'] == on[3]['key'] == 'noisy' and on[2]['coh_ratio'] == 0.3


_WL = {'U': (0.42, 4.63), 'V': (0.42, 4.63), 'Y': (2.33, 2.33)}
_SENSOR = dict(type='Collect', part='sensor', keys=('wire', 'time', 'value', 'plane_gid'))


def test_loader_gives_clean_and_noisy(jaxtpc_data_root):
    """The dataset's own geometry through the tail: dense is the clean sensor
    (as with noise off), noisy is dense + noise, digitized."""
    def ds(noise_):
        kw = dict(modalities=('sensor',), wire_lengths_per_plane=_WL, max_len=4)
        geom = JAXTPCDataset(jaxtpc_data_root, 'wire', **kw).plane_geometry()
        return JAXTPCDataset(jaxtpc_data_root, 'wire', transform=[
            _SENSOR, *sensor_tail(noise_, device='cpu', geom=geom)], **kw)
    off, on = next(iter(EventLoader(ds(False), batch_size=2))), \
        next(iter(EventLoader(ds(True), batch_size=2)))
    assert 'noisy' not in off and set(on['noisy']) == set(on['dense'])
    for g in off['dense']:
        assert torch.equal(on['dense'][g], off['dense'][g])
        assert torch.equal(on['noisy'][g], on['noisy'][g].round())
        assert float((on['noisy'][g] - on['dense'][g]).std()) > 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_runs_on_the_gpu():
    out = _tail(_batch(['ev0', 'ev1'], device='cuda'))
    assert all(x.is_cuda for x in out['noisy'].values())
    # statistically, not bit-, equal across devices; incoherent only (the
    # coherent level of a single 64-wire group spreads by design)
    inc = lambda dev: AddNoise(geom=GEOM, coherent=False)(_batch(['ev0', 'ev1'], device=dev))
    gpu, cpu = inc('cuda'), inc('cpu')
    for g in GEOM:
        sd = [float((b['noisy'][g].cpu() - b['dense'][g].cpu()).std()) for b in (gpu, cpu)]
        assert abs(sd[0] - sd[1]) < 0.05 * sd[1], sd


@pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get('DORAEMON_ROOT')),
                    reason="needs a GPU and DORAEMON_ROOT (a campaign's data/)")
def test_doraemon_on_the_gpu():
    """The real campaign through the switch, timed; noise RMS per plane."""
    import time
    from pimm_data import campaign_tasks, load_plane_registry
    root = os.environ['DORAEMON_ROOT']
    geom = load_plane_registry('cubic_wireplane_geometry.json')
    ds = JAXTPCDataset(root, 'wire', tasks=campaign_tasks(root, 'wire')[:1],
                       modalities=('sensor',), transform=[_SENSOR, *sensor_tail(True, geom=geom)])
    for gid, e in ds.plane_geometry().items():
        assert (geom[gid]['n_wires'], geom[gid]['n_ticks']) == (e['n_wires'], e['n_ticks'])
    batch = collate_fn([ds[i] for i in range(4)])
    ds.batch_transform(dict(batch))                                  # warm-up
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = ds.batch_transform(batch)
    torch.cuda.synchronize()
    dt, mem = time.time() - t0, torch.cuda.max_memory_allocated() / 2**30
    rms = {g: float((out['noisy'][g] - out['dense'][g])[out['dense'][g] == 0].std())
           for g in sorted(out['noisy'])}
    print(f"\ndoraemon tail on the GPU: {dt:.3f} s / batch of 4, peak {mem:.1f} GB; "
          f"noise RMS (ADC) {', '.join(f'{g}: {r:.2f}' for g, r in rms.items())}")
    assert all(1.5 < r < 3.0 for r in rms.values())
