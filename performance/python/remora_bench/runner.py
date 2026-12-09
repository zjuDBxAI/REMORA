"""Serial screening, repeat measurements and separate diagnostics on frozen inputs."""
from pathlib import Path
import fcntl,json,os,random,subprocess,sys
from .io import read,rows,save,table,fingerprint,sha,utc
from .selection import dense_points
from .session import Session

def state(root,stage,**extra):
    save(root/'progress.json',dict(status='RUNNING',stage=stage,pid=os.getpid(),utc=utc(),**extra))
def paused(root):
    if (root/'pause.flag').exists():raise InterruptedError('pause.flag present; remove it before resuming')
def prefix(folder,point,rep,count,phase=False):
    b,r=point;return Path(folder)/'raw'/(f'L{b}-R{r}-rep{rep}-n{count}'+('-phase' if phase else ''))
def done(folder,point,rep,count,phase=False):
    p=prefix(folder,point,rep,count,phase)
    return Path(str(p)+'.complete').exists() and Path(str(p)+'.metrics.csv').exists()
def result(folder,point,rep,count,phase=False):
    return rows(str(prefix(folder,point,rep,count,phase))+'.metrics.csv')[0]

def selected_pairs(plan,case,screen):
    if plan['protocol']['selection']=='all':return plan['points']
    chosen=set();floor=case['recall_floor']
    for variant in case['variants']:
        local=[r for r in screen if r['variant']==variant['name']]
        if not local:raise ValueError('missing screening rows')
        for metric in ['qps','p50_ms','p95_ms','p99_ms']:
            for row in dense_points(local,metric,metric=='qps',floor):chosen.add((int(row['beam']),int(row['effective_rerank'])))
            for target in plan['protocol']['targets']:
                eligible=[r for r in local if float(r['recall_at_10'])>=target]
                if eligible:
                    row=(max if metric=='qps' else min)(eligible,key=lambda x:float(x[metric]))
                    chosen.add((int(row['beam']),int(row['effective_rerank'])))
        maximum=max(float(r['recall_at_10']) for r in local)
        row=max([r for r in local if float(r['recall_at_10'])==maximum],key=lambda x:float(x['qps']))
        chosen.add((int(row['beam']),int(row['effective_rerank'])))
    return [list(x) for x in sorted(chosen)]

def _run_stage(root,plan,c,v,folder,offsets,points,rep,count,stage,phase=False):
    if all(done(folder,p,rep,count,phase) for p in points):return
    paused(root);folder.mkdir(parents=True,exist_ok=True)
    save(folder/'session.json',dict(dataset=c['dataset'],quantizer=c['quantizer'],variant=v['name'],role=v['role'],stage=stage,
        case=c,variant_config=v))
    session=Session(plan,c,v,folder,offsets)
    try:
        for i,point in enumerate(points):
            paused(root);b,r=point
            state(root,stage,dataset=c['dataset'],quantizer=c['quantizer'],variant=v['name'],repeat=rep,
                point=i+1,points=len(points),beam=b,rerank=r,native_pid=session.child.pid)
            session.measure(b,r,rep,count,phase)
    finally:session.close(error=sys.exc_info()[0] is not None)

def execute(plan,output):
    from .report import report
    root=Path(output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Cooperating suites under the same parent serialize all measured work.
        with (root.parent/'.remora-performance-timing.lock').open('a') as shared:
            fcntl.flock(shared,fcntl.LOCK_EX)
            try:_execute(plan,root,report)
            except BaseException as error:
                save(root/'progress.json',dict(status='STOPPED' if isinstance(error,(InterruptedError,KeyboardInterrupt)) else 'FAILED',
                    error=repr(error),utc=utc(),pid=os.getpid()))
                report(root);raise
    return root

def _execute(plan,root,report):
    inputs={}
    for c in plan['cases']:
        for key in ['base','graph','model','codes','queries','truth','cache_queries','offsets']:
            if c.get(key):inputs[c[key]]=fingerprint(c[key])
        for v in c['variants']:
            for key in ['ji_model','ji_codes']:
                if v.get(key):inputs[v[key]]=fingerprint(v[key])
        for v in c['variants']:
            cache=dict(c['cache'],**v.get('cache',{}))
            if cache['mode']=='profiled-fp32':
                source=Path(cache['source'])
                for name in ['hot-vectors.fbin','hot-vectors.fbin.signature','rerank-ranked-ids.ibin','rerank-ranked-ids.ibin.signature']:
                    inputs[str(source/name)]=fingerprint(source/name)
            if cache.get('adjacency_mib',0):
                for name in ['records.bin','offsets.u64','ranked-ids.ibin','signature']:
                    source=Path(cache['adjacency_source'])/name;inputs[str(source)]=fingerprint(source)
    binding=dict(plan=plan,inputs=inputs,binary_sha256=sha(Path(plan['native_directory'])/'remora_benchmark'))
    if (root/'binding.json').exists() and read(root/'binding.json')!=binding:raise ValueError('run inputs/options/binary changed; choose a fresh output directory')
    save(root/'binding.json',binding);save(root/'plan.json',plan)
    p=plan['protocol'];completed=0
    for c in plan['cases']:
        paused(root);state(root,'preparing-offsets',dataset=c['dataset'],quantizer=c['quantizer'])
        case_root=root/'runs'/c['dataset']/c['quantizer'];case_root.mkdir(parents=True,exist_ok=True)
        offsets=Path(c.get('offsets',case_root/'graph-offsets.bin'))
        if not offsets.exists():
            with (case_root/'offsets.log').open('a') as log:
                subprocess.run([str(Path(plan['native_directory'])/'remora_graph_offsets'),c['graph'],str(offsets)],check=True,stdout=log,stderr=subprocess.STDOUT)
        selection_path=case_root/'selection.json'
        if selection_path.exists():points=read(selection_path)['points']
        else:
            screen=[]
            for v in c['variants']:
                folder=case_root/v['name']/'screen'
                _run_stage(root,plan,c,v,folder,offsets,plan['points'],0,p['screen_queries'],'screen')
                for point in plan['points']:
                    row=result(folder,point,0,p['screen_queries']);row.update(dataset=c['dataset'],quantizer=c['quantizer'],variant=v['name'],rerank=row['effective_rerank'])
                    screen.append(row)
            points=selected_pairs(plan,c,screen)
            save(selection_path,dict(points=points,policy=p['selection'],screening_queries=p['screen_queries'],
                same_selected_pairs_for_all_variants=True,no_formal_measurements_used_for_selection=True))
        for repeat in range(p['repeats']):
            variants=c['variants'][repeat%len(c['variants']):]+c['variants'][:repeat%len(c['variants'])]
            order=list(points);random.Random(20261204+repeat).shuffle(order)
            for v in variants:
                _run_stage(root,plan,c,v,case_root/v['name']/f'formal-{repeat}',offsets,order,repeat,p['queries'],'formal')
            report(root)
        # Phase instrumentation runs separately; it never supplies headline QPS or latency.
        diagnostic=points[:p['diagnostic_points']]
        if p['timing_mode']=='online' and diagnostic:
            for v in c['variants']:
                _run_stage(root,plan,c,v,case_root/v['name']/'diagnostic',offsets,diagnostic,0,p['queries'],'diagnostic',True)
        if p.get('memory_point'):
            b,r=map(int,p['memory_point']);point=[b,min(b,r)]
            for v in c['variants']:
                _run_stage(root,plan,c,v,case_root/v['name']/'memory',offsets,[point],0,p['queries'],'memory')
        completed+=1;report(root)
        state(root,'case-complete',completed_cases=completed,total_cases=len(plan['cases']))
    report(root)
    save(root/'completion.json',dict(status='COMPLETE',cases=completed,utc=utc()))
    save(root/'progress.json',dict(status='COMPLETE',completed_cases=completed,total_cases=len(plan['cases']),utc=utc()))
