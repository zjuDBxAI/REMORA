"""Matrix files and input fingerprints for offline preprocessing."""
import hashlib,json,os,struct
from pathlib import Path
import numpy as np

def matrix_header(path, dtype="<f4"):
    path = Path(path)
    with path.open("rb") as f: header = f.read(8)
    if len(header) != 8: raise ValueError(f"Truncated matrix header: {path}")
    rows, dim = struct.unpack("<II", header)
    expected = 8 + rows * dim * np.dtype(dtype).itemsize
    if not rows or not dim or path.stat().st_size != expected:
        raise ValueError(f"Matrix size mismatch: {path}; expected {expected}, actual {path.stat().st_size}")
    return rows, dim

def matrix(path, dtype="<f4"):
    shape = matrix_header(path, dtype)
    return np.memmap(path, mode="r", dtype=dtype, offset=8, shape=shape)

def write_matrix(path, values, dtype="<f4"):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    array = np.ascontiguousarray(values, dtype=dtype)
    if array.ndim != 2: raise ValueError("Expected matrix")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<II", *array.shape)); array.tofile(f); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)

def file_id(path):
    """Size, mtime, and first/last MiB fingerprint; not a full-file checksum."""
    path = Path(path); st = path.stat()
    digest = hashlib.sha256(str((st.st_size, st.st_mtime_ns)).encode())
    with path.open("rb") as f:
        digest.update(f.read(1 << 20))
        if st.st_size > 1 << 20:
            f.seek(max(0, st.st_size - (1 << 20))); digest.update(f.read(1 << 20))
    return digest.hexdigest()

def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
