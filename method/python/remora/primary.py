"""Original-coordinate CPU residuals for arbitrary frozen primary dimensions."""
import ctypes
import mmap
import numpy as np
import torch
from .io import fbin_memmap


class DatasetCpuResidual:
    def __init__(self,job,batch_size=65536):
        self.device=torch.device('cpu');self.threads=int(job['threads']);self.capacity=batch_size
        self.base=fbin_memmap(job['base']);self.nodes,self.raw_dim=self.base.shape
        self.dim=((self.raw_dim+63)//64)*64
        self.cpu=ctypes.CDLL(job['cpu_reference_library']);ptr=ctypes.c_void_p
        self.cpu.primary_cpu_open.argtypes=[ctypes.c_char_p]*4;self.cpu.primary_cpu_open.restype=ptr
        self.cpu.primary_cpu_close.argtypes=[ptr];self.cpu.primary_cpu_info.argtypes=[ptr,ptr]
        self.cpu.primary_cpu_basis.argtypes=[ptr,ptr,ctypes.c_int]
        self.cpu.primary_cpu_decode.argtypes=[ptr,ptr,ctypes.c_size_t,ptr,ctypes.c_int]
        self.cpu.primary_cpu_scores.argtypes=[ptr,ptr,ptr,ctypes.c_size_t,ptr]
        kind={'rabitq':'extended-rabitq'}.get(job['method'],job['method'])
        self.context=self.cpu.primary_cpu_open(kind.encode(),job['model'].encode(),job['codes'].encode(),job.get('scorer_reconstruction','').encode())
        if not self.context:raise ValueError('native dataset primary loader rejected inputs')
        info=np.empty(3,np.uint64);self.cpu.primary_cpu_info(self.context,info.ctypes.data)
        if tuple(info[:2])!=(self.nodes,self.raw_dim):raise ValueError('primary/base dimensions differ')
        self.scorer_dim=int(info[2]);basis=np.empty((self.raw_dim,self.scorer_dim),np.float32)
        self.cpu.primary_cpu_basis(self.context,basis.ctypes.data,self.threads)
        self.query_map=basis;self.lift=torch.from_numpy(basis.T.copy())
        self.scorer=np.empty((batch_size,self.scorer_dim),np.float32)
        self.decoded=torch.empty((batch_size,self.raw_dim),dtype=torch.float32)
        self.raw_host=torch.empty((batch_size,self.raw_dim),dtype=torch.float32);self.raw=self.raw_host
        self.output=torch.zeros((batch_size,self.dim),dtype=torch.float32)
        self.native=self

    def access_pattern(self,ids):
        self.base._mmap.madvise(mmap.MADV_SEQUENTIAL if isinstance(ids,slice) else mmap.MADV_RANDOM)

    def identifiers(self,ids):
        return np.arange(*ids.indices(self.nodes),dtype=np.uint32) if isinstance(ids,slice) else np.ascontiguousarray(ids,dtype=np.uint32)

    def decode_raw(self,ids):
        ids=self.identifiers(ids);n=len(ids)
        if n>self.capacity:raise ValueError('decode batch exceeds capacity')
        self.cpu.primary_cpu_decode(self.context,ids.ctypes.data,n,self.scorer.ctypes.data,self.threads)
        torch.mm(torch.from_numpy(self.scorer[:n]),self.lift,out=self.decoded[:n])
        return self.decoded[:n]

    @torch.no_grad()
    def residual(self,ids):
        self.access_pattern(ids);n=len(range(*ids.indices(self.nodes))) if isinstance(ids,slice) else len(ids)
        np.copyto(self.raw_host.numpy()[:n],self.base[ids]);decoded=self.decode_raw(ids)
        torch.sub(self.raw[:n],decoded,out=self.output[:n,:self.raw_dim]);return self.output[:n]

    @torch.no_grad()
    def residual_from_raw(self,ids,raw):
        n=len(raw);decoded=self.decode_raw(ids)
        torch.sub(raw,decoded,out=self.output[:n,:self.raw_dim]);return self.output[:n]

    def official_scores_raw(self,query,ids):
        q=np.ascontiguousarray(query,dtype=np.float32);ids=self.identifiers(ids);out=np.empty(len(ids),np.float32)
        self.cpu.primary_cpu_scores(self.context,q.ctypes.data,ids.ctypes.data,len(ids),out.ctypes.data);return out

    def release_pages(self):self.base._mmap.madvise(mmap.MADV_DONTNEED)

    def __del__(self):
        if getattr(self,'context',None):self.cpu.primary_cpu_close(self.context)

class ScoreResidual(DatasetCpuResidual):
    """Calibrate a node-independent affine score bias in native decoders.

    Centered official SAQ includes a query-common mean correction. The basis
    alone cannot express it; infer and audit the missing raw-coordinate offset.
    Reject node-dependent or nonlinear mismatches rather than fitting them.
    """
    def __init__(self, job, batch_size=65536):
        super().__init__(job, batch_size)
        ids = np.linspace(0, self.nodes-1, 16, dtype=np.uint32)
        decoded = super().decode_raw(ids).numpy().copy()
        official = np.stack([self.official_scores_raw(q, ids) for q in np.eye(self.raw_dim, dtype='f4')], axis=1)
        difference = official-decoded
        self.bias = torch.from_numpy(difference.mean(0).astype('f4'))
        if float(torch.linalg.norm(self.bias)) < 3e-5:
            self.bias.zero_()  # Preserve the validated decoder when only FP32 roundoff differs.
        if np.max(abs(difference-self.bias.numpy())) > 3e-5:
            raise ValueError('native score reconstruction is not a common affine offset')
        rng = np.random.default_rng(20261120)
        audit = []
        for q in rng.normal(size=(4, self.raw_dim)).astype('f4'):
            q /= np.linalg.norm(q)
            error = float(np.max(abs((decoded+self.bias.numpy())@q-self.official_scores_raw(q, ids))))
            if error > 3e-5: raise ValueError('native raw score identity failed')
            audit.append(error)
        self.affine_audit = dict(offset_norm=float(torch.linalg.norm(self.bias)), max_abs_errors=audit)

    def decode_raw(self, ids):
        decoded = super().decode_raw(ids)
        decoded.add_(self.bias)
        return decoded

