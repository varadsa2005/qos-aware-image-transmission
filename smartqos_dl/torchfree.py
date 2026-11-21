"""Read PyTorch checkpoints into NumPy without installing PyTorch.

Supports the legacy (pre-1.6) stream format used by the KAIR model zoo
(dncnn3.pth) and the zip format.  Only float/double/half/long storages are
needed for convolution weights.
"""
from __future__ import annotations

import io
import pickle
import struct
import zipfile
from collections import OrderedDict

import numpy as np

_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
       "LongStorage": np.int64, "IntStorage": np.int32, "ByteStorage": np.uint8}


class _StorageType:
    def __init__(self, name):
        self.name = name


class _Storage:
    def __init__(self, key, dtype, numel):
        self.key, self.dtype, self.numel, self.data = key, dtype, numel, None


class _TensorStub:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)

    def numpy(self):
        base = self.storage.data
        item = base.itemsize
        return np.lib.stride_tricks.as_strided(base[self.offset:], self.size,
                                               [s * item for s in self.stride]).copy()


def _rebuild_tensor_v2(storage, offset, size, stride, *args):
    return _TensorStub(storage, offset, size, stride)


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, storages):
        super().__init__(f, encoding="latin1")
        self.storages = storages

    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor_v2
        if module == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, requires_grad, backward_hooks: data
        return super().find_class(module, name)

    def persistent_load(self, pid):
        # legacy: ('storage', storage_type, root_key, location, numel, view_metadata)
        # zip:    ('storage', storage_type, key, location, numel)
        _, stype, key, _loc, numel = pid[:5]
        name = stype.name if isinstance(stype, _StorageType) else str(stype)
        if key not in self.storages:
            self.storages[key] = _Storage(key, _DT[name], numel)
        return self.storages[key]


def load(path) -> "OrderedDict[str, np.ndarray]":
    if zipfile.is_zipfile(path):
        return _load_zip(path)
    with open(path, "rb") as f:
        pickle.load(f)  # magic number
        pickle.load(f)  # protocol version
        pickle.load(f)  # sys info
        storages: dict = {}
        obj = _Unpickler(f, storages).load()
        keys = pickle.load(f)
        for k in keys:
            (n,) = struct.unpack("<q", f.read(8))
            st = storages[k]
            st.data = np.frombuffer(f.read(n * np.dtype(st.dtype).itemsize), dtype=st.dtype)
    return OrderedDict((k, v.numpy()) for k, v in obj.items())


def _load_zip(path):
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    prefix = pkl[: -len("data.pkl")]
    storages: dict = {}
    obj = _Unpickler(io.BytesIO(z.read(pkl)), storages).load()
    for k, st in storages.items():
        st.data = np.frombuffer(z.read(f"{prefix}data/{k}"), dtype=st.dtype)
    return OrderedDict((k, v.numpy()) for k, v in obj.items())
