"""FP32 fbin input format: uint32 rows, uint32 columns, then row-major FP32."""
import os,struct
import numpy as np
def fbin_memmap(path: str, limit: int = 0) -> np.memmap:
    with open(path, "rb") as handle:
        header = np.fromfile(handle, dtype="<u4", count=2)
    if header.size != 2:
        raise ValueError(f"invalid fbin header: {path}")
    stored_rows, dim = int(header[0]), int(header[1])
    expected = 8 + stored_rows * dim * 4
    if os.path.getsize(path) != expected:
        raise ValueError(f"fbin size mismatch: {path}")
    rows = stored_rows if limit <= 0 else min(stored_rows, int(limit))
    return np.memmap(path, mode="r", dtype="<f4", offset=8, shape=(rows, dim))
