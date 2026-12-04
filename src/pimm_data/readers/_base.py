"""Shared lifecycle for the sharded HDF5 readers (consolidation).

Every shard reader (JAXTPC, LUCiD, optical) indexes its files the same way:
glob, build a per-shard present-event index (gap-tolerant via
:func:`read_shard_meta`), map a global ``idx`` through the cumulative
lengths, and lazily open handles (skipping empty / dangling shards). This
base owns that contract.

Subclasses set :attr:`_MODALITY` and implement ``read_event``; they override
only the genuine seams: :meth:`_index_for_shard` (LUCiD's step reader
filters by segment count) and, for LUCiD's sensor reader, an extra
:meth:`h5py_worker_init` step to capture PMT geometry.
"""

import glob
import logging
import os

import numpy as np

from .._shard_meta import read_shard_meta, open_event_files

log = logging.getLogger(__name__)

# Default event group name (``:03d`` is a minimum width, not a cap). A shard's
# actual format comes from its metadata: dprod files use ``entry_NNNNNN``.
EVENT_KEY_FMT = "event_{:03d}"


class ShardReaderBase:
    """Index/locate/open/close lifecycle shared by every shard reader."""

    _MODALITY = None  # 'step' | 'sensor' | 'hits' | 'labl' | 'label' | ...

    # -- construction -------------------------------------------------------

    def _init_shards(self):
        """Discover shards and build the index.

        Call from ``__init__`` once the subclass has set ``data_root`` /
        ``split`` / ``dataset_name`` (and any of its own attrs the index build
        depends on, e.g. ``min_segments``).
        """
        self.h5_files = self._find_files()
        assert len(self.h5_files) > 0, (
            f"No {self._MODALITY} files found for '{self.dataset_name}' in "
            f"{self.data_root}/{self.split}")
        self._initted = False
        self._pid = None
        self._h5data = []
        self._build_index()

    def _find_files(self):
        """Glob shards: ``{root}/{split}/{name}_{modality}_*.h5`` then the
        flat ``{root}/{name}_{modality}_*.h5`` fallback.

        ``self.files`` (a path, glob, or list of them), when set, replaces
        the search entirely. Within the split dir, a ``{modality}/``
        subfolder is also searched."""
        explicit = getattr(self, 'files', None)
        if explicit is not None:
            pats = [explicit] if isinstance(explicit, str) else list(explicit)
            return sorted({p for pat in pats for p in glob.glob(pat)})
        fname = f"{self.dataset_name}_{self._MODALITY}_*.h5"
        for pattern in (
            os.path.join(self.data_root, self.split, fname),
            os.path.join(self.data_root, self.split, self._MODALITY, fname),
            os.path.join(self.data_root, fname),
        ):
            files = sorted(glob.glob(pattern))
            if files:
                return files
        return []

    # -- index --------------------------------------------------------------

    def _index_for_shard(self, h5_path):
        """Present event numbers for one shard (gap-tolerant — F6).

        Override to filter (LUCiD step ``min_segments``)."""
        return read_shard_meta(h5_path)["present_events"]

    def _build_index(self):
        """Per shard: ``indices`` (present events after any filter),
        ``present`` (present events, unfiltered — what the joint index
        compares across modalities) and ``unreadable`` (shard positions that
        failed to open; they index no events, and a dataset refuses them
        unless ``allow_partial``)."""
        self.cumulative_lengths = []
        self.indices, self.present, self.unreadable = [], [], []
        self.unreadable_why = {}
        for i, h5_path in enumerate(self.h5_files):
            try:
                present = read_shard_meta(h5_path)["present_events"]
                index = self._index_for_shard(h5_path)
                # A subclass may number events in its own id space (helix's
                # coeff/cells readers: identity hashes); then the shard
                # metadata is not its presence, and its index is.
                if not np.isin(index, present).all():
                    present = index
            except Exception as e:
                log.warning("Error processing %s: %s", h5_path, e)
                present = index = np.array([], dtype=np.int64)
                self.unreadable.append(i)
                self.unreadable_why[i] = f"{type(e).__name__}: {e}"
            self.cumulative_lengths.append(len(index))
            self.indices.append(index)
            self.present.append(present)
        self.cumulative_lengths = np.cumsum(self.cumulative_lengths)
        log.info("%s: %d events from %d files", type(self).__name__,
                 int(self.cumulative_lengths[-1])
                 if len(self.cumulative_lengths) else 0, len(self.h5_files))

    # -- locate / open ------------------------------------------------------

    def locate(self, idx):
        """Global ``idx`` → ``(file_idx, event_num)``."""
        file_idx = int(np.searchsorted(self.cumulative_lengths, idx,
                                       side="right"))
        base = (int(self.cumulative_lengths[file_idx - 1])
                if file_idx > 0 else 0)
        event_num = int(self.indices[file_idx][idx - base])
        return file_idx, event_num

    def _locate_event(self, idx):
        """Global ``idx`` → ``(file_handle, event_key)``."""
        self._ensure_open()
        file_idx, event_num = self.locate(idx)
        return (self._h5data[file_idx],
                self._key_fmt(file_idx).format(event_num))

    def _shard_meta(self, file_idx):
        """Cached metadata of shard ``file_idx``, memoized per path on the
        reader so the per-event path never stats the file. The cache's name
        is this class's own (mangled), so a subclass's attributes can't
        collide with it."""
        cache = self.__dict__.setdefault('_ShardReaderBase__shard_meta', {})
        path = self.h5_files[file_idx]
        meta = cache.get(path)
        if meta is None:
            try:
                meta = read_shard_meta(path)
            except Exception:
                meta = {}
            cache[path] = meta
        return meta

    def _key_fmt(self, file_idx):
        return self._shard_meta(file_idx).get('key_fmt', EVENT_KEY_FMT)

    def event_id_of(self, idx):
        """Campaign-unique ``event_id`` of global ``idx``, or None when the
        shard does not carry one (format 1, non-dprod inputs)."""
        file_idx, event_num = self.locate(idx)
        ids = self._shard_meta(file_idx).get('event_ids')
        if ids is None or event_num >= len(ids) or ids[event_num] < 0:
            return None
        return int(ids[event_num])

    def _ensure_open(self):
        """Open handles in THIS process; reopen after a fork.

        HDF5 file descriptors must not be shared across a fork — if a handle
        was opened in the parent (e.g. a construction-time count scan) the
        DataLoader workers inherit corrupt state. We tag the open with the pid
        and reopen fresh whenever the pid changes (dropping, not closing, the
        inherited handles — the fds belong to the parent)."""
        if self._initted and self._pid == os.getpid():
            return
        if self._initted:                       # stale handles from a parent fork
            self._h5data = []
            self._initted = False
        self.h5py_worker_init()

    def h5py_worker_init(self):
        """Open one handle per shard (None for empty/dangling — F17)."""
        self._h5data = open_event_files(self.h5_files, self.indices)
        self._initted = True
        self._pid = os.getpid()

    # -- size / teardown ----------------------------------------------------

    def __len__(self):
        return (int(self.cumulative_lengths[-1])
                if len(self.cumulative_lengths) > 0 else 0)

    def close(self):
        if self._initted:
            self._h5data.close()
            self._h5data = []
            self._initted = False
