"""pimm-data — multimodal detector dataset loaders + transform library.

Imports are ordered so that registering side-effects populate the
:data:`TRANSFORMS` and :data:`DATASETS` registries before anything
downstream looks them up.
"""

# Register blosc/zstd/lz4 HDF5 filters at import so production output
# written with those codecs (run_batch --codec, default blosc-zstd) is
# transparently readable. No-op if hdf5plugin isn't installed.
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

# Registries + build function
from ._registry import Registry, build_from_cfg
from .builder import DATASETS, build_dataset
from .transform import Compose, TRANSFORMS, split_pipeline

# Collate utilities
from .collate import collate_fn, inseg_collate_fn

# Dataset classes (register themselves)
from .jaxtpc import JAXTPCDataset, campaign_tasks, production_files, stage_dirs
from .lucid import LUCiDDataset
from .optical import OpticalDataset
from .pilarnet import PILArNetH5Dataset
from .multimodal import MultiModalEventDataset

# Detector-specific transforms (Apply, MultiCrop, RemapSegment, ...)
from . import detector_transforms  # noqa: F401

# Torch-free public surface: HDF5 readers + the joint cross-modality index
# helper. This is the "bring-your-own-framework / roll-your-own-Dataset" path —
# the reader/index/decode layer imports only numpy/h5py (no torch), so a JAX or
# numpy consumer can read events without the torch transform layer. (Note: torch
# is still a required *install* dep — see ADR §5 — this exposes the framework-
# neutral reader code, not a torch-free import path.)
from .readers import (
    EdepSimStepReader, JAXTPCStepDepositReader, JAXTPCSensorReader,
    JAXTPCHitsReader, JAXTPCLabelReader,
    LUCiDStepReader, LUCiDSensorReader, LUCiDHitsReader, LUCiDLablReader,
    OpticalSensorReader, OpticalEastWestReader,
)
from ._joint_index import build_joint_index

# Extension surface for OUT-OF-TREE detector families (helix's coeff corpus is
# the first). These were reachable only as underscore modules, so an external
# family had to import pimm_data._dataset_base / ._shard_meta / .readers._base --
# a private seam with no declared dependency and no test crossing it. Exporting
# them makes the contract explicit: THIS is what a family may subclass, and
# breaking it is a breaking change rather than someone else's problem.
from ._shard_meta import read_shard_meta
from .readers._base import ShardReaderBase
from ._dataset_base import ShardEventDataset

# Plane-geometry registry (loaded from a JAXTPC-exported config JSON)
from .geometry import load_plane_registry, dataset_geometry_kwargs, pixel_hits_to_mm

# Flat-prefixed batch boundary helpers (REDESIGN)
from .batch_ops import to_batched_coords, split_event

# Transforms on the collated batch (the tail after Collect)
from . import dense_ops  # noqa: F401
from . import dense_ops_jax  # noqa: F401  (going to dense, jax path)
from .batch_transforms import (
    move_to_device, content_seed, Mix3D, ToDevice, BatchTransformMixin,
)
from .detector_transforms import AddNoise, Digitize, sensor_tail
from .loader import EventLoader, seed_worker

__all__ = [
    "AddNoise",
    "Digitize",
    "sensor_tail",
    "Registry",
    "build_from_cfg",
    "DATASETS",
    "build_dataset",
    "Compose",
    "TRANSFORMS",
    "collate_fn",
    "inseg_collate_fn",
    "JAXTPCDataset",
    "production_files",
    "campaign_tasks",
    "stage_dirs",
    "LUCiDDataset",
    "OpticalDataset",
    "PILArNetH5Dataset",
    "MultiModalEventDataset",
    # readers + joint index (torch-free public surface)
    "EdepSimStepReader",
    "JAXTPCStepDepositReader",
    "JAXTPCSensorReader",
    "JAXTPCHitsReader",
    "JAXTPCLabelReader",
    "LUCiDStepReader",
    "LUCiDSensorReader",
    "LUCiDHitsReader",
    "LUCiDLablReader",
    "OpticalSensorReader",
    "OpticalEastWestReader",
    "build_joint_index",
    # the tail after Collect, and the loader that runs it
    "EventLoader",
    "seed_worker",
    "move_to_device",
    "content_seed",
    "Mix3D",
    "ToDevice",
    "BatchTransformMixin",
    "load_plane_registry",
    "dataset_geometry_kwargs",
    "pixel_hits_to_mm",
    # flat-prefixed batch boundary helpers (REDESIGN)
    "to_batched_coords",
    "split_event",
    "ShardEventDataset",
    "ShardReaderBase",
    "read_shard_meta",
]

__version__ = "0.6.0"
