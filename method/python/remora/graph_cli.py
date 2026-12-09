"""Single offline nearest-neighbor job, without experiment dispatch or measurement."""
import fcntl,json,os,signal,time
from pathlib import Path
from .graph_io import matrix,file_id,identity,save_json,write_matrix


def add_parser(subs):
    p=subs.add_parser('knn',help='exhaustive FP32 construction neighbors on CPU or GPUs')
    for flag in ['base','queries','output']:
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--backend',choices=['cpu','gpu'],default='cpu')
    p.add_argument('--topk',type=int,default=100)
    p.add_argument('--block-rows',type=int,default=1000000)
    p.add_argument('--query-batch-size',type=int,default=1024)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--devices',type=int,nargs='+',default=[0])
    p.add_argument('--min-headroom-gib',type=float,default=96,
        help='GPU scanner host-RAM reserve, matching the original default')


def run(a):
    # Set the environment before importing the optional GPU Faiss module.
    os.environ['NVIDIA_TF32_OVERRIDE']='0'
    if min(a.threads,a.block_rows,a.query_batch_size,a.topk)<=0 or a.min_headroom_gib<0:
        raise ValueError('invalid threads, block, query batch, top-k or headroom')
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'knn.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _locked(a)


def _locked(a):
    base,queries=matrix(a.base),matrix(a.queries)
    if base.shape[1]!=queries.shape[1] or a.topk>len(base):
        raise ValueError('construction matrix dimensions or top-k disagree')
    if a.backend=='gpu':
        from . import graph_knn_gpu as scanner
        scanner.MINIMUM_HEADROOM_BYTES=int(a.min_headroom_gib*2**30)
        info=scanner.implementation(a.devices)
    else:
        from . import graph_knn_cpu as scanner
        info=scanner.implementation()
    signature=dict(algorithm=scanner.ALGORITHM,
        inputs=dict(base=file_id(a.base),queries=file_id(a.queries)),implementation=info,
        scanner_source=file_id(Path(scanner.__file__)),
        shape=list(base.shape),query_shape=list(queries.shape),topk=a.topk,
        block_rows=a.block_rows,query_batch_size=a.query_batch_size,threads=a.threads)
    meta=a.output/'knn.metadata.json';ids_path=a.output/'knn.ids.ibin';scores_path=a.output/'knn.scores.fbin'
    if meta.exists():
        saved=json.loads(meta.read_text())
        if saved['signature']!=signature or saved['ids_id']!=file_id(ids_path) or saved['scores_id']!=file_id(scores_path):
            raise ValueError('completed KNN inputs or outputs changed; use a new directory')
        print('[reuse] completed construction KNN',flush=True);return

    def progress(event):
        save_json(a.output/'knn-progress.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**event))
        print(f"[KNN] {event['completed_rows']}/{event['total_rows']}; checkpoint={event['checkpoint_rows']}",flush=True)

    started=time.monotonic()
    if a.backend=='gpu':
        # Keep both SIGTERM and keyboard interruption compatible with the original block checkpoints.
        stopped=[];previous={}
        def stop(signum,frame):stopped.append(f'signal {signum}')
        for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP]:
            previous[sig]=signal.signal(sig,stop)
        try:
            with a.base.open('rb') as stream:
                ids,scores,details=scanner.scan(base,queries,a.topk,devices=a.devices,
                    block_rows=a.block_rows,query_batch_size=a.query_batch_size,
                    signature=signature,checkpoint_path=a.output/'knn.checkpoint.npz',
                    progress=progress,stop=stopped,base_fd=stream.fileno(),merge_threads=a.threads)
            if stopped:raise InterruptedError(stopped[0])
        finally:
            for sig,handler in previous.items():signal.signal(sig,handler)
    else:
        ids,scores,details=scanner.scan(base,queries,a.topk,base_batch_size=a.block_rows,
            query_batch_size=a.query_batch_size,threads=a.threads,signature=signature,
            checkpoint_path=a.output/'knn.checkpoint.npz',checkpoint_interval_s=0,progress=progress)
    # Streaming output avoids an additional full-size candidate copy.
    if a.backend=='gpu':
        scanner.write_streaming_matrix(ids_path,ids,'<u4');scanner.write_streaming_matrix(scores_path,scores,'<f4')
    else:
        write_matrix(ids_path,ids,'<u4');write_matrix(scores_path,scores,'<f4')
    save_json(meta,dict(signature=signature,signature_id=identity(signature),
        ids_id=file_id(ids_path),scores_id=file_id(scores_path),complete=True,
        elapsed_s=time.monotonic()-started,checkpoint_info=details))
    print(ids_path.resolve(),flush=True)
