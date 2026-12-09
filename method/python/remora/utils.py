"""Small portable IO/provenance helpers."""
from pathlib import Path
import datetime,hashlib,json,struct
import numpy as np

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def identity(path):
    p=Path(path).resolve();s=p.stat();return dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def matrix(path,values,dtype='<f4'):
    a=np.ascontiguousarray(values,dtype=dtype);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('wb') as f:f.write(struct.pack('<II',*a.shape));f.write(a.tobytes())

