"""Shared-codebook descent and loss-gated discrete assignment refinement."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from .model import JointInnovationModel,compute_model_id,write_model,read_model
from .optimization import CenteredObjective,descent_step,lloyd_step
from .product import predict,mm_reencode
from .utils import read,save,sha,utc

def assign(values,books,batch=4096):
    groups,_,width=books.shape;result=np.empty((len(values),groups),'u1')
    bt=torch.from_numpy(books);norm=(bt*bt).sum(2)[:,None,:];transpose=bt.transpose(1,2).contiguous()
    with torch.no_grad():
        for lo in range(0,len(values),batch):
            hi=min(lo+batch,len(values));x=torch.from_numpy(np.array(values[lo:hi],copy=True)).reshape(-1,groups,width).permute(1,0,2).contiguous()
            result[lo:hi]=(-2*torch.bmm(x,transpose)+norm+(x*x).sum(2)[:,:,None]).argmin(2).T.numpy().astype('u1')
    return result

def make_model(job,geometry,books,counts,rotation,stage):
    groups,_,width=books.shape;dim=groups*width
    fw=geometry['forward']@rotation;inv=rotation.T@geometry['inverse']
    indices=np.arange(dim,dtype='u4').reshape(groups,width)
    artifact=int(job['signature'][:16],16) or 1
    metric=int(hashlib.sha256(fw.tobytes()).hexdigest()[:16],16) or 1
    bits=np.full(groups,8,'u4');widths=np.full(groups,width,'u4')
    model_id=compute_model_id(artifact,metric,fw,indices,widths,bits,books)
    model=JointInnovationModel(artifact,model_id,job['nodes'],dim,groups*8,metric,0.,
        geometry['mean'],fw,inv,geometry['balanced_spectrum'],indices,widths,bits,
        np.asarray(books,'f4'),np.asarray(counts,'u8'),stage)
    model.validate();return model

def fit_initial(job,geometry,fit,seed,epochs=4,lloyd_steps=2):
    dim=len(geometry['mean']);groups=job['groups'];width=dim//groups
    sample=(np.pad(fit,((0,0),(0,dim-job['physical_dim'])))-geometry['mean'])@geometry['forward']
    selected=np.random.default_rng(seed).choice(len(sample),256,replace=len(sample)<256)
    books=sample[selected].reshape(256,groups,width).transpose(1,0,2).copy();eye=np.eye(dim,dtype='f4')
    for epoch in range(epochs):
        for _ in range(lloyd_steps):books=lloyd_step(sample,eye,books,'cpu')
        print('initialization',epoch+1,'/',epochs,flush=True)
    labels=assign(sample,books)
    counts=np.stack([np.bincount(labels[:,g],minlength=256) for g in range(groups)])
    return make_model(job,geometry,books,counts,eye,'query-aware-initialization')

def validation_metrics(pools,prediction):
    recall=[];mse=[]
    for p in range(pools.pool_count):
        lo,hi=pools.bounds(p);ids=pools.node_ids[lo:hi]
        exact=pools.exact_scores[lo:hi];scores=pools.primary_scores[lo:hi]+prediction[lo:hi]
        erank=np.lexsort((ids,-exact));arank=np.lexsort((ids,-scores));k=min(10,hi-lo)
        recall.append(len(set(ids[erank[:k]])&set(ids[arank[:k]]))/k)
        error=pools.targets[lo:hi].astype('f8')-prediction[lo:hi];mse.append(float(np.mean((error-error.mean())**2)))
    return dict(fixed_pool_recall=float(np.mean(recall)),centered_mse=float(np.mean(mse)))

def refine(shared,output,epochs=3,full_sweeps=3,recoding_budget=20000):
    """Current Full/fixed-R: centered loss, adaptive regularization, O=I."""
    from .pools import Pools
    shared,output=Path(shared),Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'training-complete.json').exists():return
    job=read(shared/'job.json');torch.set_num_threads(job['threads'])
    with np.load(shared/'geometry.npz') as a:geometry={k:a[k].copy() for k in a.files}
    with np.load(shared/'events.npz') as a:
        fields=['query_ids','beams','offsets','node_ids','targets','exact_scores','primary_scores']
        train,valid=[Pools(**{k:a[s+'_'+k].copy() for k in fields}) for s in ['train','validation']]
    with np.load(shared/'support.npz') as a:nodes=a['nodes'];penalty=a['adaptive']
    features=np.load(shared/'features.npy');targets=np.load(shared/'targets.npy',mmap_mode='r')
    node_targets=np.asarray(targets[nodes]);initial=read_model(str(shared/'initial-model.npz'))
    books=initial.prototypes.copy();counts=initial.prototype_counts.copy()
    codes=np.load(shared/'initial-codes.npy').copy();initial_codes=codes.copy();unseen=np.ones(len(codes),bool);unseen[nodes]=False
    rotation=np.eye(initial.dim,dtype='f4')
    lengths=np.diff(train.offsets);error=train.targets.astype('f8')-predict(train,codes,features,books,'product','cpu')
    error-=np.repeat(np.add.reduceat(error,train.offsets[:-1])/lengths,lengths)
    energy=np.bincount(train.node_ids,weights=np.repeat(1./lengths,lengths)*error*error,minlength=len(codes))
    global_ids=np.load(shared/'candidate-node-ids.npy');warm=nodes[np.lexsort((global_ids[nodes],-energy[nodes]))][:recoding_budget]
    engine=CenteredObjective(train,features,nodes,node_targets,penalty,'cpu',16384,center=True)
    history=[];best=-1.
    def record(stage,detail=None):
        nonlocal best
        metrics=validation_metrics(valid,predict(valid,codes,features@rotation,books,'product','cpu'))
        loss=engine.evaluate(books,rotation,codes);improved=metrics['fixed_pool_recall']>best+1e-12
        if improved:
            best=metrics['fixed_pool_recall'];np.save(output/'codes.npy',codes)
            write_model(str(output/'model.npz'),make_model(job,geometry,books,counts,rotation,stage))
        history.append(dict(stage=stage,validation=metrics,objective=loss,selected=improved,detail=detail))
        save(output/'history.json',history);save(output/'progress.json',dict(stage=stage,utc=utc(),**metrics))
        print(stage,metrics,flush=True)
    record('initial')
    for epoch in range(epochs):
        books,rotation,detail=descent_step(engine,books,rotation,codes,'books',.05,10)
        changed=mm_reencode(train,codes,features@rotation,books,'product',nodes,node_targets@rotation,penalty,warm,'cpu',center=True)
        if not np.array_equal(codes[unseen],initial_codes[unseen]):raise AssertionError('unseen assignments changed')
        record('candidate-'+str(epoch+1),dict(codebook=detail,recoding=changed))
    # Restore the validated best epoch before the fixed-codebook assignment sweeps.
    selected=read_model(str(output/'model.npz'));books=selected.prototypes.copy();codes=np.load(output/'codes.npy').copy()
    for epoch in range(full_sweeps):
        changed=mm_reencode(train,codes,features,books,'product',nodes,node_targets,penalty,nodes,'cpu',center=True)
        if not np.array_equal(codes[unseen],initial_codes[unseen]):raise AssertionError('unseen assignments changed')
        record('recode-'+str(epoch+1),dict(recoding=changed))
    save(output/'training-complete.json',dict(status='COMPLETE',variant='full-fixed-R',extra_rotation='identity',
        objective='candidate-centered score error + support-adaptive geometry',
        epochs=epochs,full_support_sweeps=full_sweeps,recoding_budget=recoding_budget,
        selected_validation_within_pool_recall=best,selection='strictly higher fixed-pool recall; ties keep earlier checkpoint',
        model_sha256=sha(output/'model.npz'),codes_sha256=sha(output/'codes.npy'),utc=utc()))

