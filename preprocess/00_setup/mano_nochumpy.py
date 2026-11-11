"""Convert official MANO v1.2 pickles (chumpy-based) into plain-numpy pickles.

chumpy does not import on Python 3.12, so we unpickle with a stub class that
captures each chumpy array's state and turns it back into a numpy array.
"""
import pickle
import sys
from pathlib import Path

import numpy as np


class _ChStub:
    def __init__(self, *args, **kwargs):
        self._state = None

    def __setstate__(self, state):
        self._state = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _ChStub
        return super().find_class(module, name)


def _to_numpy(v):
    if not isinstance(v, _ChStub):
        return v
    st = v._state
    if "x" in st:  # plain Ch
        return np.asarray(st["x"])
    if "a" in st and "idxs" in st:  # Select: a.ravel()[idxs].reshape(preferred_shape)
        return _to_numpy(st["a"]).ravel()[st["idxs"]].reshape(st["preferred_shape"])
    raise ValueError(f"unexpected chumpy state keys: {sorted(st)}")


def convert(src: Path, dst: Path) -> None:
    with open(src, "rb") as f:
        data = _Unpickler(f, encoding="latin1").load()
    clean = {k: _to_numpy(v) for k, v in data.items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump(clean, f)
    print(f"{src.name} -> {dst}  keys={sorted(clean)}")


if __name__ == "__main__":
    src_dir, dst_dir = Path(sys.argv[1]), Path(sys.argv[2])
    for side in ("LEFT", "RIGHT"):
        convert(src_dir / f"MANO_{side}.pkl", dst_dir / f"MANO_{side}.pkl")
