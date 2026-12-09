"""Repeat aggregation, measured recall frontiers, index bytes and visit matching."""
from pathlib import Path
import collections,json,math,statistics,struct
from .io import read,rows,table,unique_size
from .selection import dense_points

METRICS=['qps','mean_ms','p50_ms','p95_ms','p99_ms','recall_at_10','visited','expanded','comparisons',
    'cache_hit_rate','direct_ops_per_query','direct_requested_bytes_per_query','graph_hit_rate']
def number(value):
    try:return float(value)
    except (TypeError,ValueError):return None
def payload_width(path,n,dim):
    with Path(path).open('rb') as f:h=f.read(72)
    if h[:8]==b'GPCOD01\0':
        _,version,head,count,width,flags,artifact=struct.unpack('<8sIIQIIQ',h[:40])
        if count!=n or Path(path).stat().st_size!=head+n*width:raise ValueError('invalid primary code size')
    elif h[:8]==b'SAQCODE1':
        _,version,head,count,width,*_=struct.unpack('<8sII6Q',h[:64])
        if count!=n or Path(path).stat().st_size!=head+n*width:raise ValueError('invalid SAQ code size')
    elif h[:8]==b'RBQROAR1':
        _,version,metric,rotation,bits,count,raw,padded,binary,extra,rotbytes=struct.unpack('<8sIIII6Q',h)
        width=binary+extra
        if count!=n or raw!=dim or Path(path).stat().st_size!=72+rotbytes+n*width:raise ValueError('invalid RaBitQ code size')
    else:raise ValueError('unknown primary code layout')
    return width
def side_width(path,n):
    with Path(path).open('rb') as f:h=f.read(48)
    magic,version,count,dim,bits,groups,artifact,model=struct.unpack('<8sIQIIIQQ',h)
    if magic!=b'JIRCODE1' or version not in [1,2,3] or count!=n:raise ValueError('residual code header')
    return (Path(path).stat().st_size-48)/n

def collect(root):
    measured=[]
    for meta in sorted((root/'runs').glob('*/*/*/*/session.json')):
        context=read(meta)
        for source in sorted((meta.parent/'raw').glob('*.metrics.csv')):
            if not Path(str(source).replace('.metrics.csv','.complete')).exists():continue
            part=rows(source)
            if len(part)!=1:raise ValueError('native metric row count')
            r=part[0];r.update({k:context[k] for k in ['dataset','quantizer','variant','role','stage']})
            r.update(metrics_path=str(source),rerank=r['effective_rerank'])
            if context['stage']=='formal' and int(r['phase_timing']):raise ValueError('instrumentation in headline results')
            measured.append(r)
    return measured

def memory_rows(root,measured):
    result=[]
    for r in measured:
        if r['stage']!='memory':continue
        context=read(Path(r['metrics_path']).parents[1]/'session.json');c=context['case'];v=context['variant_config']
        n,dim=c['nodes'],c['dimension'];pw=payload_width(c['codes'],n,dim);sw=side_width(v['ji_codes'],n) if v.get('ji_codes') else 0
        primary_files=[c['graph'],c['model'],c['codes']];extra=[v['ji_model'],v['ji_codes']] if sw else []
        size=unique_size(primary_files+extra);reference=unique_size([c['graph'],c['base']]);rss=int(r['peak_rss_bytes'])
        mandatory=sum(int(r[k]) for k in ['graph_bytes','primary_code_bytes','refiner_code_bytes','codebooks_transform_bytes'])
        cache=int(r['cache_payload_bytes'])+int(r['cache_lookup_bytes'])
        other=rss-mandatory-cache
        row={k:r[k] for k in ['dataset','quantizer','variant','role','timing_mode','beam','rerank','queries','threads','cache_hit_rate','direct_ops_per_query']}
        row.update(nodes=n,dimension=dim,index_bytes=size,index_size_GiB=size/2**30,peak_RSS_GiB=rss/2**30,
            bytes_per_vector=pw+sw,primary_bytes_per_vector=pw,residual_bytes_per_vector=sw,
            code_compression=(dim*4)/(pw+sw),index_compression=reference/size,
            index_compression_reference='FP32 database plus this same graph',
            graph_index_file_bytes=Path(c['graph']).stat().st_size,
            primary_codes_file_bytes=Path(c['codes']).stat().st_size,
            standalone_primary_model_file_bytes=0 if Path(c['model']).samefile(c['codes']) else Path(c['model']).stat().st_size,
            residual_codes_file_bytes=Path(v['ji_codes']).stat().st_size if sw else 0,
            residual_model_file_bytes=Path(v['ji_model']).stat().st_size if sw else 0,
            runtime_including_cache_bytes=int(r['runtime_buffer_bytes']),runtime_other_estimate_bytes=other,
            memory_stack_valid=other>=0,metrics_path=r['metrics_path'])
        for k in ['graph_bytes','primary_code_bytes','refiner_code_bytes','codebooks_transform_bytes','cache_payload_bytes',
                  'cache_lookup_bytes','graph_cache_payload_bytes','graph_cache_lookup_bytes','peak_rss_bytes','memory_limit_bytes']:
            row[k]=int(r[k]);row[k.removesuffix('_bytes')+'_GiB']=int(r[k])/2**30
        result.append(row)
    return result

def report(output,aggregation='mean'):
    if aggregation not in ['mean','median']:raise ValueError('invalid repeat aggregation')
    summarize=statistics.mean if aggregation=='mean' else statistics.median
    root=Path(output).resolve()
    if not (root/'plan.json').exists():return []
    plan=read(root/'plan.json');p=plan['protocol'];measured=collect(root);folder=root/'report'
    table(folder/'measurements.csv',measured)
    groups=collections.defaultdict(list)
    for r in measured:
        if r['stage']=='formal':groups[(r['dataset'],r['quantizer'],r['variant'],r['timing_mode'],int(r['beam']),int(r['rerank']))].append(r)
    aggregate=[]
    for (ds,q,v,mode,b,depth),part in sorted(groups.items()):
        if len(part)!=p['repeats'] or {int(r['repeat']) for r in part}!=set(range(p['repeats'])):continue
        if len({r['recall_at_10'] for r in part})!=1:raise ValueError('recall changed between repeats')
        if any(int(r['queries'])!=p['queries'] or int(r['threads'])!=p['threads'] for r in part):raise ValueError('formal workload differs')
        r=dict(dataset=ds,quantizer=q,variant=v,role=part[0]['role'],timing_mode=mode,beam=b,rerank=depth,
            repeats=p['repeats'],queries=p['queries'],threads=p['threads'],phase_timing=0,memory_limit_GiB=p['memory_limit_gib'],repeat_aggregation=aggregation)
        for metric in METRICS:r[metric]=summarize(float(x[metric]) for x in part)
        r.update(qps_min=min(float(x['qps']) for x in part),qps_max=max(float(x['qps']) for x in part),
            peak_rss_bytes=max(int(x['peak_rss_bytes']) for x in part),metrics_paths=json.dumps([x['metrics_path'] for x in part]))
        aggregate.append(r)
    table(folder/'formal-aggregate.csv',aggregate)
    curves=[];equal=[];coverage=[]
    for c in plan['cases']:
        for v in c['variants']:
            part=[r for r in aggregate if (r['dataset'],r['quantizer'],r['variant'])==(c['dataset'],c['quantizer'],v['name'])]
            for policy in [aggregation,'extrema']:
                local=[dict(r,qps=r['qps'] if policy==aggregation else r['qps_max' if v['role']=='remora' else 'qps_min']) for r in part]
                for metric in ['qps','p50_ms','p95_ms','p99_ms']:
                    points=dense_points(local,metric,metric=='qps',c['recall_floor'])
                    for point in points:curves.append(dict(point,plot_metric=metric,plot_policy=policy,
                        latency_policy=aggregation+' across repeats at the selected configuration'))
                for target in sorted(t for t in set([c['recall_floor']]+p['targets']) if t>=c['recall_floor']):
                    eligible=[r for r in local if r['recall_at_10']>=target]
                    if eligible:
                        best=max(eligible,key=lambda r:(r['qps'],-r['beam'],-r['rerank']))
                        equal.append(dict(best,target_recall=target,policy=policy,achieved=True))
                    else:equal.append(dict(dataset=c['dataset'],quantizer=c['quantizer'],variant=v['name'],role=v['role'],
                        target_recall=target,policy=policy,achieved=False,timing_mode=p['timing_mode']))
            if part:
                maximum=max(r['recall_at_10'] for r in part)
                for percent in range(math.ceil(c['recall_floor']*100-1e-8),min(99,int(maximum*100))+1):
                    count=sum(percent<=r['recall_at_10']*100<percent+1 for r in part)
                    coverage.append(dict(dataset=c['dataset'],quantizer=c['quantizer'],variant=v['name'],percent_bin=percent,
                        measured_points=count,covered=count>0,status='MEASURED' if count else 'NO_OBSERVED_POINT'))
    table(folder/'curve-points.csv',curves);table(folder/'equal-recall.csv',equal);table(folder/'percent-coverage.csv',coverage)
    speed=[]
    for c in plan['cases']:
        baselines=[v for v in c['variants'] if v['role']=='baseline'];enhanced=[v for v in c['variants'] if v['role']=='remora']
        for a in baselines:
            for b in enhanced:
                selected={(r['variant'],r['target_recall'],r['policy']):r for r in equal if r['dataset']==c['dataset'] and r['quantizer']==c['quantizer']}
                for target in sorted(t for t in set([c['recall_floor']]+p['targets']) if t>=c['recall_floor']):
                    for policy in [aggregation,'extrema']:
                        x,y=[selected.get((v['name'],target,policy)) for v in [a,b]]
                        if x and y and x['achieved'] and y['achieved']:
                            speed.append(dict(dataset=c['dataset'],quantizer=c['quantizer'],baseline=a['name'],remora=b['name'],target_recall=target,
                                policy=policy,timing_mode=p['timing_mode'],baseline_QPS=x['qps'],remora_QPS=y['qps'],speedup=y['qps']/x['qps'],
                                baseline_P95_ms=x['p95_ms'],remora_P95_ms=y['p95_ms'],baseline_recall=x['recall_at_10'],remora_recall=y['recall_at_10'],
                                baseline_beam=x['beam'],baseline_rerank=x['rerank'],remora_beam=y['beam'],remora_rerank=y['rerank']))
    table(folder/'speedup.csv',speed);table(folder/'memory-index.csv',memory_rows(root,measured))
    summaries=[];grouped=collections.defaultdict(list)
    for r in speed:grouped[(r['dataset'],r['quantizer'],r['baseline'],r['remora'],r['policy'],r['timing_mode'])].append(r)
    for (ds,q,a,b,policy,mode),part in sorted(grouped.items()):
        ratios=[r['speedup'] for r in part]
        summaries.append(dict(dataset=ds,quantizer=q,baseline=a,remora=b,policy=policy,timing_mode=mode,
            targets_compared=len(part),target_recalls=json.dumps([r['target_recall'] for r in part]),
            speedup_arithmetic_mean=statistics.mean(ratios),speedup_geometric_mean=math.exp(statistics.mean(math.log(x) for x in ratios)),
            speedup_min=min(ratios),speedup_max=max(ratios)))
    table(folder/'speedup-summary.csv',summaries)
    table(folder/'phase-diagnostics.csv',[r for r in measured if r['stage']=='diagnostic'])
    return aggregate

def matched_visits(output,low=.888,high=.902,qps_gap=.05,band_1b=(.698,.702),aggregation='mean'):
    root=Path(output).resolve();report(root,aggregation);data=rows(root/'report/formal-aggregate.csv');selected=[];allpairs=[]
    for dataset,quantizer,mode in sorted({(r['dataset'],r['quantizer'],r['timing_mode']) for r in data}):
        lo,hi=band_1b if dataset=='T2I-1B' else (low,high)
        part=[r for r in data if (r['dataset'],r['quantizer'],r['timing_mode'])==(dataset,quantizer,mode) and lo<=float(r['recall_at_10'])<=hi]
        variants={(r['variant'],r['role']) for r in part};found=False
        for av,ar in variants:
            if ar!='baseline':continue
            for bv,br in variants:
                if br!='remora':continue
                pairs=[]
                for a in [r for r in part if r['variant']==av]:
                    for b in [r for r in part if r['variant']==bv]:
                        x,y=float(a['qps']),float(b['qps']);gap=abs(x-y)/((x+y)/2)
                        if gap>qps_gap:continue
                        reduction=100*(1-float(b['visited'])/float(a['visited']))
                        row=dict(dataset=dataset,quantizer=quantizer,baseline=av,remora=bv,timing_mode=mode,recall_low=lo,recall_high=hi,
                            baseline_QPS=x,remora_QPS=y,qps_gap_fraction=gap,baseline_recall=a['recall_at_10'],remora_recall=b['recall_at_10'],
                            baseline_visited=float(a['visited']),remora_visited=float(b['visited']),visited_reduction_percent=reduction,
                            baseline_beam=a['beam'],baseline_rerank=a['rerank'],remora_beam=b['beam'],remora_rerank=b['rerank'],status='MATCHED')
                        pairs.append(row);allpairs.append(row)
                if pairs:
                    selected.append(max(pairs,key=lambda r:(r['visited_reduction_percent'],-r['qps_gap_fraction'])));found=True
        if not found:selected.append(dict(dataset=dataset,quantizer=quantizer,timing_mode=mode,recall_low=lo,recall_high=hi,status='NEEDS_SUPPLEMENT'))
    table(root/'report/matched-visits.csv',selected);table(root/'report/matched-visits-feasible.csv',allpairs)
    return selected
