"""Auto-imported by Python in the ZeroPlantSeg subprocesses (run_zps.py puts this folder on PYTHONPATH).
- Always: restores what NumPy 1.24 removed (np.int/np.float/... aliases, object arrays from ragged lists).
- Without CUDA (Mac, CPU-only machines): redirects hardcoded CUDA requests to MPS/CPU, float16 -> float32 and, on MPS,
  float64 -> float32. Machines with CUDA are left alone.
Set ZPS_DEVICE=cpu (or mps) to force the fallback even when CUDA exists."""
import functools
import os

import numpy as np
import torch

for _n, _t in {"int": int, "float": float, "bool": bool, "object": object, "complex": complex, "str": str}.items():
    if _n not in vars(np):                         # old code (detectron2 forks, OVSeg, ...) still uses these aliases
        setattr(np, _n, _t)


def _ragged_ok(fn):                                # NumPy < 1.24 turned ragged input into an object array; 1.24+ raises
    @functools.wraps(fn)
    def wrapper(obj, *a, **k):
        try:
            return fn(obj, *a, **k)
        except ValueError as e:
            if "inhomogeneous" in str(e) and not a and "dtype" not in k:
                return fn(obj, dtype=object, **k)
            raise
    return wrapper


np.array, np.asarray, np.asanyarray = map(_ragged_ok, (np.array, np.asarray, np.asanyarray))

if os.environ.get("ZPS_DEVICE") or not torch.cuda.is_available():
    DEV = os.environ.get("ZPS_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
    MPS = DEV == "mps"
    torch.cuda.is_available = lambda: False        # take the non-CUDA branches

    def _fix(d):
        if (isinstance(d, str) and d.startswith("cuda")) or (isinstance(d, torch.device) and d.type == "cuda"):
            return DEV
        return torch.float32 if d is torch.float16 or (MPS and d is torch.float64) else d   # no fp16 here; MPS has no fp64

    def _f32(x):
        low = (torch.float16, torch.float64) if MPS else (torch.float16,)
        if isinstance(x, torch.Tensor) and x.dtype in low:
            return x.float()
        if isinstance(x, torch.nn.Module) and any(t.dtype in low for t in (*x.parameters(), *x.buffers())):
            return x.float()
        return x

    for cls in (torch.Tensor, torch.nn.Module):
        def _patch(cls, orig=cls.to):
            cls.to = lambda self, *a, **k: orig(_f32(self), *map(_fix, a), **{n: _fix(v) for n, v in k.items()})
            cls.cuda = lambda self, *a, **k: orig(_f32(self), DEV)
            cls.half = lambda self: self           # CUDA-era .half() calls become no-ops
        _patch(cls)

    if MPS:                                        # numpy float64 arrays -> float32 tensors
        _from_numpy = torch.from_numpy
        torch.from_numpy = lambda a: _from_numpy(a.astype("float32") if a.dtype == "float64" else a)