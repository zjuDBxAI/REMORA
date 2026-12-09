"""True byte-packed 8-bit-group codes and the shared online decoder format."""
from pathlib import Path
import struct
import numpy as np

HEADER='<8sIQIIIQQ'
def open_codes(path,model,mode='r',create=False):
    if not np.all(model.bits==8):raise ValueError('byte packing requires 8-bit groups')
    p=Path(path);expected=struct.pack(HEADER,b'JIRCODE1',3,model.node_count,model.dim,model.budget_bits,model.groups,model.artifact_id,model.model_id)
    size=48+model.node_count*model.groups
    if create:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('wb') as f:f.write(expected);f.truncate(size)
    with p.open('rb') as f:actual=f.read(48)
    if actual!=expected or p.stat().st_size!=size:raise ValueError('model/code identity or shape mismatch')
    return np.memmap(p,mode=mode,dtype='u1',offset=48,shape=(model.node_count,model.groups))

def export_online(path,model,omit_query_bias=True):
    model.validate();p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('wb') as f:
        f.write(struct.pack('<8sIIIIQQQQ',b'JIONL002',2,model.dim,model.groups,model.budget_bits,model.node_count,model.artifact_id,model.model_id,model.groups*256))
        mean=np.zeros(model.dim,'f4') if omit_query_bias else model.residual_mean
        f.write(np.asarray(mean,'<f4').tobytes());f.write(np.asarray(model.inverse_transform,'<f4').tobytes())
        for g in range(model.groups):f.write(struct.pack('<IIIIQQ',8*g,8,256,int(model.group_dims[g]),g*256*model.max_group_dim,g*model.max_group_dim))
        for g in range(model.groups):f.write(np.asarray(model.indices(g),'<u4').tobytes())
        for g in range(model.groups):f.write(np.asarray(model.codebook(g),'<f4').tobytes())

