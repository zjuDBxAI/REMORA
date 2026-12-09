"""Portable preparation, initialized-REMORA pool capture and streaming encoding."""
from pathlib import Path
import json,math,os,subprocess
import numpy as np
import torch
from .io import fbin_memmap
from .model import build_joint_transform,read_model,write_model
from .optimization import balanced_rotation
from .primary import ScoreResidual
from .pools import Pools
from .training import fit_initial,assign,validation_metrics,refine
from .storage import open_codes,export_online
from .utils import read,save,sha,identity,signature,utc

FIELDS=['query_ids','beams','offsets','node_ids','targets','exact_scores','primary_scores']

def load_config(path,native_dir=None):
    path=Path(path).resolve();cfg=read(path)
    for key in ['base','model','codes','graph','queries','scorer_reconstruction']:
        if cfg.get(key):cfg[key]=str((path.parent/cfg[key]).resolve())
    if native_dir:
        native=Path(native_dir).expanduser().resolve()
    else:
        native=Path(cfg.get('native_directory',Path(__file__).resolve().parents[2]/'build'))
        if not native.is_absolute():native=(path.parent/native).resolve()
    cfg.update(cpu_reference_library=str(native/'libremora_primary_cpu.so'),collector=str(native/'remora_capture'))
    for p in [cfg['cpu_reference_library'],cfg['collector']]:
        if not Path(p).is_file():raise FileNotFoundError('Build the native tools first: '+p)
    base=fbin_memmap(cfg['base']);queries=fbin_memmap(cfg['queries'])
    if queries.shape[1]!=base.shape[1]:raise ValueError('base/query dimensionality differs')
    cfg['physical_dim']=base.shape[1];cfg['nodes']=len(base)
    cfg.setdefault('method','opq-pq');cfg.setdefault('seed',20261120);cfg.setdefault('bits',64)
    cfg.setdefault('threads',min(32,len(os.sched_getaffinity(0))));cfg.setdefault('train_queries',4096);cfg.setdefault('validation_queries',1024)
    cfg.setdefault('beams',[50,75,100,125,150,200]);cfg.setdefault('fit_rows',100000);cfg.setdefault('batch_rows',65536)
    cfg.setdefault('epochs',3);cfg.setdefault('full_sweeps',3);cfg.setdefault('recoding_budget',20000)
    cfg.setdefault('global_epochs',4);cfg.setdefault('lloyd_steps',2)
    if cfg['bits']%8 or not 8<=cfg['bits']<=1024:raise ValueError('budget must be 8..1024 bits in whole-byte groups')
    for key in ['threads','train_queries','validation_queries','fit_rows','batch_rows','global_epochs','lloyd_steps']:
        if cfg[key]<1:raise ValueError(key+' must be positive')
    if min(cfg['epochs'],cfg['full_sweeps'],cfg['recoding_budget'])<0:raise ValueError('negative refinement configuration')
    count=cfg['train_queries']+cfg['validation_queries']
    if len(queries)<count:raise ValueError('not enough train + validation queries')
    if not cfg['beams'] or min(cfg['beams'])<10 or max(cfg['beams'])>len(base):raise ValueError('invalid training beam widths')
    # No held-out test file is consumed by this training interface.
    train={q.tobytes() for q in queries[:cfg['train_queries']]}
    if any(q.tobytes() in train for q in queries[cfg['train_queries']:count]):raise ValueError('training/validation query content overlaps')
    cfg['groups']=cfg['bits']//8;cfg['padded_dim']=((cfg['physical_dim']+63)//64)*64
    cfg['inputs']={k:identity(cfg[k]) for k in ['base','model','codes','graph','queries']}
    if cfg.get('scorer_reconstruction'):cfg['inputs']['scorer_reconstruction']=identity(cfg['scorer_reconstruction'])
    cfg['signature']=signature(cfg)
    return cfg

def check_inputs(job):
    for key,expected in job['inputs'].items():
        if identity(job[key])!=expected:raise ValueError('frozen input changed: '+key)

def source(job):return ScoreResidual(job,batch_size=job['batch_rows'])

def encode_initial(job,model,path,provider,checkpoint=None,overrides=None):
    """Resume complete batches, using initialization codes plus stored overrides."""
    path=Path(path);cursor=0;key=dict(model=signature(dict(model_id=model.model_id)),job=job['signature'])
    if overrides is not None:
        ids,labels=overrides;key['override_shape']=[len(ids),model.groups]
        import hashlib
        key['override_sha256']=hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest()
    if checkpoint and Path(checkpoint).exists():
        saved=read(checkpoint)
        if saved['key']!=key:raise ValueError('encoding checkpoint belongs to another model or job')
        cursor=saved['completed_rows']
    if not 0<=cursor<=job['nodes']:raise ValueError('invalid encoding cursor')
    side=open_codes(path,model,'r+',create=cursor==0)
    for lo in range(cursor,job['nodes'],provider.capacity):
        hi=min(lo+provider.capacity,job['nodes']);raw=provider.residual(slice(lo,hi)).numpy()[:,:job['physical_dim']].copy()
        values=(np.pad(raw,((0,0),(0,model.dim-job['physical_dim'])))-model.residual_mean)@model.forward_transform
        codes=assign(values,model.prototypes)
        if overrides is not None:
            begin,end=np.searchsorted(ids,[lo,hi]);codes[np.asarray(ids[begin:end],'i8')-lo]=labels[begin:end]
        side[lo:hi]=codes;side.flush();provider.release_pages()
        if checkpoint:save(checkpoint,dict(key=key,completed_rows=hi,total_rows=job['nodes'],utc=utc()))
        print('encoding',hi,'/',job['nodes'],flush=True)
    return side

def _geometry(job,provider,root):
    raw=job['physical_dim'];dim=job['padded_dim'];qs=np.asarray(fbin_memmap(job['queries']))[:job['train_queries']+job['validation_queries']]
    fit_ids=np.sort(np.random.default_rng(job['seed']).choice(job['nodes'],min(job['fit_rows'],job['nodes']),replace=False))
    fit=np.empty((len(fit_ids),raw),'f4')
    for lo in range(0,len(fit_ids),provider.capacity):fit[lo:lo+provider.capacity]=provider.residual(fit_ids[lo:lo+provider.capacity]).numpy()[:,:raw];provider.release_pages()
    q=qs[:job['train_queries']].astype('f8');W=q.T@q/len(q)
    mean,fw,inv,sp,diag=build_joint_transform(fit,W,1e-6)
    spectrum=np.pad(sp,(0,dim-raw));perm=balanced_rotation(spectrum,8)
    forward=np.eye(dim,dtype='f4');inverse=forward.copy();forward[:raw,:raw]=fw;inverse[:raw,:raw]=inv
    forward=forward@perm;inverse=perm.T@inverse;order=np.argmax(perm,axis=0)
    geom=dict(mean=np.pad(mean,(0,dim-raw)),forward=forward,inverse=inverse,spectrum=spectrum,balanced_spectrum=spectrum[order])
    np.savez(root/'reference-geometry.npz',**geom);np.save(root/'fit-residual.npy',fit);np.save(root/'fit-node-ids.npy',fit_ids)
    save(root/'alignment.json',dict(metric='training-query uncentered second moment',training_queries=job['train_queries'],spectrum_unpadded=True,diagnostics=diag))
    return geom,fit,qs

def _capture(job,root,reference):
    capture=root/'capture';capture.mkdir(exist_ok=True);nq=job['train_queries']+job['validation_queries']
    command=[job['collector'],'--primary-kind',{'rabitq':'extended-rabitq'}.get(job['method'],job['method']),
        '--primary-model',job['model'],'--primary-codes',job['codes'],'--graph',job['graph'],'--queries',job['queries'],
        '--beam',str(max(job['beams'])),'--training-beams',' '.join(map(str,job['beams'])),'--query-start','0','--query-limit',str(nq),
        '--threads',str(job['threads']),'--out-prefix',str(capture),'--ji-model',str(reference/'online.bin'),
        '--ji-side-codes',str(reference/'side.bin'),'--ji-query-space','raw','--capture-signature',job['signature']]
    save(capture/'command.json',dict(command=command,pool_scope='final beam at each width',traversal='primary + initialized REMORA64',targets='exact minus primary-only score'))
    with (capture/'capture.log').open('a') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)

def _load_captured(job,root,provider,queries):
    result=[];qt=torch.as_tensor(np.array(queries,copy=True))
    for start,end in [(0,job['train_queries']),(job['train_queries'],len(queries))]:
        qids=[];beams=[];ids=[];scores=[];lengths=[]
        for path in sorted((root/'capture').glob('q*/complete.json'),key=lambda p:int(p.parent.name[1:])):
            d=read(path);lo=max(start,d['query_start']);hi=min(end,d['query_end'])
            if lo>=hi:continue
            if d.get('capture_signature')!=job['signature'] or not d.get('residual_enabled'):raise ValueError('unexpected capture protocol')
            for b in job['beams']:
                begin=(lo-d['query_start'])*b;finish=(hi-d['query_start'])*b
                a=np.fromfile(path.parent/f'b{b}.ids.u32','<u4')[begin:finish]
                s=np.fromfile(path.parent/f'b{b}.primary.f32','<f4')[begin:finish]
                if len(a)!=(hi-lo)*b or len(s)!=len(a):raise ValueError('incomplete candidate capture')
                qids.append(np.arange(lo,hi));beams.append(np.full(hi-lo,b));ids.append(a);scores.append(s);lengths.extend([b]*(hi-lo))
        qids=np.concatenate(qids);beams=np.concatenate(beams);ids=np.concatenate(ids);primary=np.concatenate(scores)
        owners=np.repeat(qids,lengths);keys=(owners.astype('u8')<<np.uint64(32))|ids.astype('u8')
        unique,inverse=np.unique(keys,return_inverse=True);exact_unique=np.empty(len(unique),'f4')
        for lo in range(0,len(unique),provider.capacity):
            hi=min(lo+provider.capacity,len(unique));nodes=(unique[lo:hi]&np.uint64(0xffffffff)).astype('u4');qid=(unique[lo:hi]>>np.uint64(32)).astype('i8')
            values=torch.from_numpy(np.array(provider.base[nodes],copy=True));exact_unique[lo:hi]=(values*qt[qid]).sum(1).numpy();provider.release_pages()
        exact=exact_unique[inverse];result.append(Pools(qids,beams,np.r_[0,np.cumsum(lengths)],ids,exact-primary,exact,primary))
    return result

def prepare(job,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if (root/'shared-complete.json').exists():return
    provider=source(job);geom,fit,queries=_geometry(job,provider,root)
    reference=root/'reference-initialization';reference.mkdir(exist_ok=True)
    rjob=dict(job,groups=8)
    if (reference/'model.npz').exists():model=read_model(str(reference/'model.npz'))
    else:
        model=fit_initial(rjob,geom,fit,job['seed'],job['global_epochs'],job['lloyd_steps']);write_model(str(reference/'model.npz'),model)
    encode_initial(job,model,reference/'side.bin',provider,reference/'encoding-progress.json')
    export_online(reference/'online.bin',model)
    _capture(job,root,reference);train,valid=_load_captured(job,root,provider,queries)

    # Retain the same underlying alignment spectrum and adapt only grouping/padding.
    groups=job['groups'];old_dim=len(geom['mean']);dim=math.ceil(old_dim/groups)*groups
    oldperm=balanced_rotation(geom['spectrum'],8);unperm=np.argsort(np.argmax(oldperm,axis=0));pad=dim-old_dim
    spectrum=np.pad(geom['spectrum'],(0,pad));permutation=balanced_rotation(spectrum,groups);order=np.argmax(permutation,axis=0)
    fw=np.eye(dim,dtype='f4');inv=fw.copy();fw[:old_dim,:old_dim]=geom['forward']@oldperm.T;inv[:old_dim,:old_dim]=oldperm@geom['inverse']
    geometry=dict(mean=np.pad(geom['mean'],(0,pad)),forward=fw@permutation,inverse=permutation.T@inv,spectrum=spectrum,balanced_spectrum=spectrum[order])
    job=dict(job,padded_dim=dim);save(root/'job.json',job);np.savez(root/'geometry.npz',**geometry)
    features=np.pad(queries,((0,0),(0,dim-job['physical_dim'])))@geometry['inverse'].T;np.save(root/'features.npy',features)
    global_ids=np.union1d(train.node_ids,valid.node_ids).astype('u4');np.save(root/'candidate-node-ids.npy',global_ids)
    targets=np.lib.format.open_memmap(root/'targets.npy',mode='w+',dtype='f4',shape=(len(global_ids),dim))
    for lo in range(0,len(global_ids),provider.capacity):
        residual=provider.residual(global_ids[lo:lo+provider.capacity]).numpy()[:,:job['physical_dim']].copy()
        targets[lo:lo+provider.capacity]=(np.pad(residual,((0,0),(0,dim-job['physical_dim'])))-geometry['mean'])@geometry['forward'];provider.release_pages()
    targets.flush();del targets
    bias=queries@geometry['mean'][:job['physical_dim']]
    for pool in [train,valid]:
        pool.targets-=np.repeat(bias[pool.query_ids],np.diff(pool.offsets));pool.node_ids=np.searchsorted(global_ids,pool.node_ids).astype('u4')
    np.savez(root/'events.npz',**{split+'_'+k:getattr(pool,k) for split,pool in [('train',train),('validation',valid)] for k in FIELDS})
    lengths=np.diff(train.offsets);qid=np.repeat(train.query_ids,lengths);weights=np.repeat(1./lengths,lengths)
    keys=(train.node_ids.astype('u8')<<np.uint64(32))|qid.astype('u8');pairs,idx=np.unique(keys,return_inverse=True)
    weight=np.bincount(idx,weights=weights);pair_nodes=(pairs>>np.uint64(32)).astype('i8')
    mass=np.bincount(pair_nodes,weights=weight,minlength=len(global_ids));squares=np.bincount(pair_nodes,weights=weight**2,minlength=len(global_ids))
    seen=mass>0;neff=np.zeros(len(global_ids));neff[seen]=mass[seen]**2/squares[seen]
    # Padding has zero spectral weights and does not alter effective dimension.
    raw_spectrum=geom['spectrum'].astype('f8');deff=float(raw_spectrum.sum()**2/np.sum(raw_spectrum**2))
    nodes=np.flatnonzero(seen);adaptive=mass[nodes]*deff/neff[nodes]
    np.savez(root/'support.npz',nodes=nodes,mass=mass,neff=neff,adaptive=adaptive)
    initial=fit_initial(job,geometry,fit,job['seed'],job['global_epochs'],job['lloyd_steps'])
    write_model(str(root/'initial-model.npz'),initial)
    np.save(root/'initial-codes.npy',assign(np.load(root/'targets.npy',mmap_mode='r'),initial.prototypes))
    save(root/'shared-complete.json',dict(status='COMPLETE',candidate_traversal='initialized-remora64',pool_scope='final beam',
        train_pools=train.pool_count,validation_pools=valid.pool_count,training_seen_nodes=len(nodes),candidate_nodes=len(global_ids),
        D_eff=deff,affine_primary_audit=provider.affine_audit,utc=utc()))

def train(config,output,native_dir=None):
    job=load_config(config,native_dir);output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    binding=output/'input-config.json'
    if binding.exists() and read(binding)!=job:raise ValueError('training inputs/options changed; use a fresh output directory')
    save(binding,job);check_inputs(job);torch.set_num_threads(job['threads'])
    prepare(job,output/'shared');refine(output/'shared',output/'selected',job['epochs'],job['full_sweeps'],job['recoding_budget'])
    save(output/'training-complete.json',dict(status='COMPLETE',model=str(output/'selected/model.npz'),variant='full-fixed-R',utc=utc()))
    return output

def encode(training_root,output=None):
    root=Path(training_root).resolve();job=read(root/'input-config.json');check_inputs(job);torch.set_num_threads(job['threads'])
    if not (root/'training-complete.json').exists():raise ValueError('training is incomplete')
    out=Path(output).resolve() if output else root/'deployment';out.mkdir(parents=True,exist_ok=True)
    initial=read_model(str(root/'shared/initial-model.npz'));final=read_model(str(root/'selected/model.npz'))
    if not np.array_equal(initial.forward_transform,final.forward_transform):raise ValueError('this encoder requires the fixed-rotation model')
    ids=np.load(root/'shared/candidate-node-ids.npy');labels=np.load(root/'selected/codes.npy')
    binding=dict(job_signature=job['signature'],model_sha256=sha(root/'selected/model.npz'),assignments_sha256=sha(root/'selected/codes.npy'))
    if (out/'binding.json').exists() and read(out/'binding.json')!=binding:raise ValueError('deployment output belongs to another checkpoint')
    save(out/'binding.json',binding)
    if (out/'completion.json').exists():
        with open(out/'side.bin','rb') as f:header=f.read(48)
        side=open_codes(out/'side.bin',final);del side
        if read(out/'completion.json')['model_sha256']!=sha(out/'online.bin'):raise ValueError('exported decoder changed')
        return out
    # Preserve the deployed recipe: initial geometric codes outside captured
    # nodes, selected checkpoint assignments inside them, selected final decoder.
    provider=source(job);temporary=out/'codes-initial-model.bin'
    target=out/'side.bin'
    import struct,shutil
    checkpoint=out/'encoding-progress.json'
    renamed=not temporary.exists() and target.exists() and checkpoint.exists() and read(checkpoint)['completed_rows']==job['nodes']
    if renamed:
        side=open_codes(target,final);del side
    else:
        side=encode_initial(job,initial,temporary,provider,checkpoint,(ids,labels));side.flush();del side
        temporary.replace(target)
    from .storage import HEADER
    with target.open('r+b') as f:f.write(struct.pack(HEADER,b'JIRCODE1',3,final.node_count,final.dim,final.budget_bits,final.groups,final.artifact_id,final.model_id))
    export_online(out/'online.bin',final);shutil.copy2(root/'selected/model.npz',out/'model.npz')
    # A finished encoding need not reopen the initialization-header temporary.
    save(out/'completion.json',dict(status='COMPLETE',nodes=job['nodes'],bits_per_vector=final.budget_bits,
        payload_bytes=job['nodes']*final.groups,side_file_bytes=target.stat().st_size,model_sha256=sha(out/'online.bin'),
        unseen_policy='initial geometric assignments; selected final codebooks decode them',utc=utc()))
    return out

