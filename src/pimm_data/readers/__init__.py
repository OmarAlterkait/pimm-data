"""Readers for detector HDF5 files.

Each reader is self-contained: given a data_root and split, it discovers
shard files, builds an event index, and exposes ``read_event(idx)``
returning a flat ``dict[str, np.ndarray]``.
"""

from .edepsim_step import EdepSimStepReader
from .jaxtpc_step_deposit import JAXTPCStepDepositReader
from .jaxtpc_sensor import JAXTPCSensorReader
from .jaxtpc_hits import JAXTPCHitsReader
from .jaxtpc_label import JAXTPCLabelReader
from .lucid_step import LUCiDStepReader
from .lucid_sensor import LUCiDSensorReader
from .lucid_hits import LUCiDHitsReader
from .lucid_labl import LUCiDLablReader
from .optical_sensor import OpticalSensorReader, OpticalEastWestReader

__all__ = [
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
]
