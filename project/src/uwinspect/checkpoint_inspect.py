"""Inspect a PyTorch checkpoint WITHOUT executing it and without needing torch.

A .pth file is a zip containing a pickle. Unpickling can run arbitrary code, so
this module uses a whitelisting unpickler: only OrderedDict and the tensor
rebuild helpers are allowed, and tensors are replaced by (shape, dtype) stubs.
Any other referenced class is reported and refused.

Output: top-level keys, every tensor name/shape, parameter count, and the
non-tensor metadata (epoch, scores, config...) so the architecture can be
reconstructed and verified before the weights are ever loaded.
"""
from __future__ import annotations

import collections
import io
import math
import pickle
import pickletools
import zipfile
from pathlib import Path


class TensorStub:
    def __init__(self, shape, storage):
        self.shape, self.storage = tuple(shape), storage

    def __repr__(self) -> str:
        return f"Tensor{list(self.shape)}"


def _rebuild(storage, offset, size, stride, *args, **kwargs):
    return TensorStub(size, storage)


def _numpy_safe():
    """NumPy array reconstruction helpers: they rebuild data, they cannot run code.
    PyTorch's own weights_only loader allow-lists the same functions."""
    import codecs
    import numpy as np
    try:
        from numpy.core.multiarray import _reconstruct
    except ImportError:  # NumPy 2 moved it
        from numpy._core.multiarray import _reconstruct
    return {
        ("_codecs", "encode"): codecs.encode,
        ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
        ("numpy._core.multiarray", "_reconstruct"): _reconstruct,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }


_SAFE = {
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild,
    ("torch._utils", "_rebuild_parameter"): lambda t, *a, **k: t,
    ("collections", "OrderedDict"): collections.OrderedDict,
    **_numpy_safe(),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _SAFE:
            return _SAFE[(module, name)]
        if module == "torch" and name.endswith("Storage"):
            return name
        raise pickle.UnpicklingError(f"refused global {module}.{name}")

    def persistent_load(self, pid):
        return pid[1] if isinstance(pid, tuple) and len(pid) > 1 else pid


def referenced_globals(raw: bytes) -> list[str]:
    found, strings = set(), []
    for op, arg, _ in pickletools.genops(raw):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            strings.append(arg)
        elif op.name == "GLOBAL":
            found.add(arg.replace(" ", "."))
        elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
            found.add(f"{strings[-2]}.{strings[-1]}")
    return sorted(found)


def inspect_checkpoint(path: str | Path) -> dict:
    with zipfile.ZipFile(path) as z:
        pkl_name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        raw = z.read(pkl_name)
    report: dict = {"file": str(path), "globals_referenced": referenced_globals(raw)}
    try:
        obj = _SafeUnpickler(io.BytesIO(raw)).load()
    except pickle.UnpicklingError as exc:
        report["error"] = f"unsafe content, not loaded: {exc}"
        return report

    tensors: dict[str, list[int]] = {}
    meta: dict = {}

    def walk(o, prefix=""):
        if isinstance(o, TensorStub):
            tensors[prefix] = list(o.shape)
        elif isinstance(o, dict):
            for k, val in o.items():
                walk(val, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(o, (list, tuple)) and o and all(isinstance(x, TensorStub) for x in o):
            for i, x in enumerate(o):
                walk(x, f"{prefix}[{i}]")
        else:
            meta[prefix] = o if isinstance(o, (int, float, str, bool, type(None))) else repr(o)[:200]

    walk(obj)
    report["top_level_keys"] = list(obj.keys()) if isinstance(obj, dict) else type(obj).__name__
    report["metadata"] = meta
    report["n_tensors"] = len(tensors)
    report["n_parameters"] = sum(math.prod(s) for s in tensors.values())
    report["tensors"] = tensors
    report["has_optimizer_state"] = any("optim" in k.lower() for k in report["top_level_keys"]) \
        if isinstance(report["top_level_keys"], list) else False
    report["has_batchnorm_running_stats"] = any(k.endswith("running_mean") for k in tensors)
    return report
