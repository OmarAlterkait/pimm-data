"""Shared pytest fixtures.

Default: tests run against synthetic data written to a session-scoped tmp
dir by :mod:`pimm_data.testing`. No external data is needed — a fresh clone
can run the full suite end-to-end.

Override: point ``JAXTPC_DATA_ROOT`` / ``JAXTPC_PIXEL_DATA_ROOT`` at a dprod
campaign's ``data/`` directory (``.../doraemon_2026_f3_10k/data``; the tests
read its first complete task, or ``JAXTPC_TASK``), or
``LUCID_DATA_ROOT`` at a real v3 LUCiD dataset, to run the same tests on
production output.

Tests that only make sense on real data should use
``@pytest.mark.real_data_only`` — it auto-skips when we fall back to the
synthesizer.
"""

import importlib.util
import os

import pytest

# Load jax FIRST, before pytest imports any test module (and so before torch,
# h5py and ~140 other extension modules land in the process). Importing it late
# — as `test_noise_jax.py`'s importorskip does — segfaults the interpreter during
# `jax/_src/tree_util.py`'s import, inside a garbage collection, but only once
# __pycache__ is warm. The crash is timing-sensitive to heap state, so it comes
# and goes as unrelated test code is added; controlling the load order removes
# the sensitivity instead of chasing it.
#
# find_spec first, and NO array/PRNGKey construction here: importing jax must not
# initialise the CUDA backend at collection time, or a node with an absent or
# broken driver fails to COLLECT rather than skipping.
try:
    if importlib.util.find_spec("jax") is not None:
        import jax  # noqa: F401
except Exception:                      # absent, broken, or unimportable — fine
    pass

from pimm_data.testing import (make_production_sample, make_lucid_sample,
                               make_optical_sample)

_LUCID_SUBDIRS = ('step', 'sensor', 'hits', 'labl')


def _lucid_root(tmp_path_factory):
    override = os.environ.get('LUCID_DATA_ROOT')
    if override:
        missing = [d for d in _LUCID_SUBDIRS
                   if not os.path.isdir(os.path.join(override, d))]
        if missing:
            pytest.skip(f"LUCID_DATA_ROOT={override} lacks {missing}")
        return override
    root = str(tmp_path_factory.mktemp('lucid_synth'))
    make_lucid_sample(root)
    return root


def _one_task(root, readout, out):
    """A campaign of the first complete task of ``root`` (symlinks to its
    files), so the tests read real data without indexing all of it."""
    from pimm_data import campaign_tasks, production_files
    task = os.environ.get('JAXTPC_TASK') or campaign_tasks(root, readout)[0]
    for paths in production_files(root, readout, tasks=task).values():
        for p in paths:
            dst = os.path.join(out, os.path.relpath(p, root))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(p, dst)
    return out


def _campaign_root(env_var, readout, tmp_path_factory):
    """A dprod campaign ``data/`` root holding ``readout``: the env var's,
    else a synthetic one."""
    override = os.environ.get(env_var)
    if override:
        if not os.path.isdir(os.path.join(override, f'jaxtpc_{readout}')):
            pytest.skip(f"{env_var}={override} has no jaxtpc_{readout}/")
        return _one_task(override, readout,
                         str(tmp_path_factory.mktemp(f'campaign_{readout}')))
    return make_production_sample(
        str(tmp_path_factory.mktemp(f'production_{readout}')), readout)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_data_only: skip when running against the synthetic fixture "
        "(i.e. no *_DATA_ROOT env var set).")


def pytest_collection_modifyitems(config, items):
    """Skip `real_data_only` tests when neither env var is set.

    Conservative: a test's mode is determined by which env var its
    fixture uses, but pytest doesn't know that at collection time.
    We apply the skip if *both* env vars are unset, which covers the
    fresh-clone / CI case where nothing is available.
    """
    if os.environ.get('JAXTPC_DATA_ROOT') or os.environ.get('LUCID_DATA_ROOT'):
        return
    skip_marker = pytest.mark.skip(
        reason="real_data_only: set JAXTPC_DATA_ROOT or LUCID_DATA_ROOT")
    for item in items:
        if 'real_data_only' in item.keywords:
            item.add_marker(skip_marker)


@pytest.fixture(scope='session')
def jaxtpc_data_root(tmp_path_factory):
    """A campaign ``data/`` root with the wire readout
    (``JAXTPCDataset(root, 'wire', ...)``)."""
    return _campaign_root('JAXTPC_DATA_ROOT', 'wire', tmp_path_factory)


@pytest.fixture(scope='session')
def jaxtpc_pixel_data_root(tmp_path_factory):
    """A campaign ``data/`` root with the pixel readout."""
    return _campaign_root('JAXTPC_PIXEL_DATA_ROOT', 'pixel', tmp_path_factory)


@pytest.fixture(scope='session')
def lucid_data_root(tmp_path_factory):
    return _lucid_root(tmp_path_factory)


@pytest.fixture(scope='session')
def optical_data_root(tmp_path_factory):
    """Optical (PMT light) dataset — ``label_N`` chunk schema.

    Prefers ``OPTICAL_DATA_ROOT`` when set (must contain a ``sensor/`` subdir);
    otherwise falls back to a synthetic fixture.
    """
    override = os.environ.get('OPTICAL_DATA_ROOT')
    if override:
        if not os.path.isdir(os.path.join(override, 'sensor')):
            pytest.skip(f"OPTICAL_DATA_ROOT={override} has no sensor/ subdir")
        return override
    root = str(tmp_path_factory.mktemp('optical_synth'))
    make_optical_sample(root, dataset_name='optical', n_events=3, n_files=2)
    return root


@pytest.fixture(scope='session')
def optical_eastwest_data_root(tmp_path_factory):
    """Optical east/west fixture (``light_output.h5`` schema).

    Prefers ``OPTICAL_EASTWEST_DATA_ROOT`` (must contain a ``sensor/`` subdir);
    otherwise a synthetic east/west dataset.
    """
    override = os.environ.get('OPTICAL_EASTWEST_DATA_ROOT')
    if override:
        if not os.path.isdir(os.path.join(override, 'sensor')):
            pytest.skip(f"OPTICAL_EASTWEST_DATA_ROOT={override} has no sensor/")
        return override
    root = str(tmp_path_factory.mktemp('optical_ew_synth'))
    make_optical_sample(root, dataset_name='light', n_events=3, n_files=1,
                        n_channels=8, schema='east_west')
    return root


@pytest.fixture(scope='session')
def wand_synth_data_root(tmp_path_factory):
    """Synthetic WAND-like layout for MultiModalEventDataset event-class recipes:
    two single-particle config dirs (the names the recipes' sources reference)."""
    root = str(tmp_path_factory.mktemp('wand_synth'))
    for cfg in ('config_000001', 'config_000003', 'config_000002', 'config_000005'):
        make_lucid_sample(os.path.join(root, cfg), dataset_name='wc',
                          n_events=6, n_sensors=64, n_hits=200)
    return root


@pytest.fixture(scope='session')
def jaxtpc_is_synthetic():
    """True when the JAXTPC fixture falls back to the synthesizer."""
    return 'JAXTPC_DATA_ROOT' not in os.environ


@pytest.fixture(scope='session')
def lucid_is_synthetic():
    """True when the LUCiD fixture falls back to the synthesizer."""
    return 'LUCID_DATA_ROOT' not in os.environ
