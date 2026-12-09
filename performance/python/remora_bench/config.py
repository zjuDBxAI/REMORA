"""Resolve data paths, validate experiment boundaries and freeze a run plan."""
from pathlib import Path
import copy,json,math
from .io import read,shape,slug,cpus_for_workers

KINDS=['opq-pq','qaq','extended-rabitq','saq','leanvec-ood']
DEFAULTS=dict(timing_mode='online',threads=8,cpus=None,memory_limit_gib=256,reserve_gib=8,
    queries=10000,screen_queries=2000,screen_stride=1,warmup_queries=100,profile_queries=1000,
    repeats=3,lock_memory=False,selection='percent-frontiers',recall_floor=.7,
    targets=[.7,.8,.85,.9,.95,.98,.99],remora_policy='sparse4',diagnostic_points=3,
    memory_point=[200,200],parity_queries=8,timeout_seconds=86400)

def expand_grid(grid):
    preset=grid.get('preset','short-dense')
    beams=grid.get('beams',list(range(20,201,5))+list(range(250,2001,50)) if preset=='short-dense' else list(range(100,2001,50)))
    reranks=grid.get('reranks',[0]+list(range(10,201,5)))
    if preset not in ['short-dense','original-grid']:raise ValueError('unknown grid preset')
    if not beams or not reranks or any(int(x)!=x or x<10 for x in beams) or any(int(x)!=x or (x!=0 and x<10) for x in reranks):
        raise ValueError('invalid beam/rerank grid')
    return sorted({(int(b),min(int(b),int(r))) for b in beams for r in reranks})

def load(path,native_dir=None):
    path=Path(path).resolve();cfg=read(path);p=dict(DEFAULTS,**cfg.get('protocol',{}))
    for key in ['threads','memory_limit_gib','queries','screen_queries','profile_queries','repeats','screen_stride']:
        if not isinstance(p[key],int) or p[key]<1:raise ValueError(key+' must be a positive integer')
    if p['repeats']!=3:raise ValueError('formal measurements require exactly three repeats')
    if p['reserve_gib']<0 or p['warmup_queries']<0 or p['parity_queries']<0:raise ValueError('invalid reserve or warmup')
    if p['memory_limit_gib']<=p['reserve_gib']:raise ValueError('reserve exhausts memory limit')
    if p['timing_mode'] not in ['online','prepared']:raise ValueError('unknown timing mode')
    if p['selection'] not in ['all','percent-frontiers']:raise ValueError('unknown selection policy')
    if not 0<=p['recall_floor']<=1 or any(not 0<=x<=1 for x in p['targets']):raise ValueError('recall targets must be fractions in [0, 1]')
    p['cpus']=cpus_for_workers(p['threads'],p['cpus'])
    native=Path(native_dir).resolve() if native_dir else (path.parent/cfg.get('native_directory','../build')).resolve()
    for name in ['remora_benchmark','remora_graph_offsets','remora_cache_prepare']:
        if not (native/name).is_file():raise FileNotFoundError('compile native tool: '+str(native/name))
    cases=copy.deepcopy(cfg['cases']);keys=set()
    for c in cases:
        for key in ['dataset','quantizer']:slug(c[key],allow_dot=key=='dataset')
        key=(c['dataset'],c['quantizer'])
        if key in keys:raise ValueError('duplicate dataset/quantizer case')
        keys.add(key)
        if c['primary_kind'] not in KINDS:raise ValueError('unsupported primary kind')
        for key in ['base','graph','model','codes','queries','truth','cache_queries']:
            c[key]=str((path.parent/c[key]).resolve(strict=True))
        if c.get('offsets'):c['offsets']=str((path.parent/c['offsets']).resolve(strict=True))
        if Path(c['queries']).samefile(c['cache_queries']):raise ValueError('test and cache-profile query files must be separate')
        n,d=shape(c['base']);nq,dq=shape(c['queries']);nt,dt=shape(c['truth'],allow_distances=True);np,dp=shape(c['cache_queries'])
        count=c.setdefault('profile_queries',p['profile_queries'])
        if d!=dq or d!=dp or nq<p['queries'] or nq<(p['screen_queries']-1)*p['screen_stride']+1 or nt<nq or dt<10 or np<count+p['warmup_queries']:
            raise ValueError('query/base/truth/profile matrix sizes disagree')
        c.update(nodes=n,dimension=d,recall_floor=c.get('recall_floor',p['recall_floor']))
        if not 0<=c['recall_floor']<=1:raise ValueError('case recall floor outside [0, 1]')
        cache=c.setdefault('cache',{});cache.setdefault('mode','all-fp32');cache.setdefault('graph_storage','resident')
        if cache['mode'] not in ['all-fp32','profiled-fp32']:raise ValueError('unknown cache mode')
        if cache['graph_storage'] not in ['resident','disk','auto']:raise ValueError('unknown graph storage')
        for key in ['source','adjacency_source']:
            if cache.get(key):cache[key]=str((path.parent/cache[key]).resolve(strict=True))
        if cache['mode']=='profiled-fp32' and not cache.get('source'):raise ValueError('profiled-fp32 needs a prepared cache source')
        seen=set()
        for v in c['variants']:
            slug(v['name'])
            if v['name'] in seen:raise ValueError('duplicate variant name')
            seen.add(v['name']);v.setdefault('role','remora' if v.get('ji_model') else 'baseline')
            if v['role'] not in ['baseline','remora']:raise ValueError('variant role must be baseline or remora')
            if bool(v.get('ji_model'))!=bool(v.get('ji_codes')):raise ValueError('both residual files are required')
            for key in ['ji_model','ji_codes']:
                if v.get(key):v[key]=str((path.parent/v[key]).resolve(strict=True))
            for key in ['source','adjacency_source']:
                if v.get('cache',{}).get(key):v['cache'][key]=str((path.parent/v['cache'][key]).resolve(strict=True))
            v.setdefault('remora_policy',p['remora_policy'] if v.get('ji_model') else 'full')
            v.setdefault('kernel','primary16' if c['primary_kind']=='opq-pq' else 'fused-prefetch')
            if not v.get('ji_model') and v['remora_policy']!='full':raise ValueError('primary-only traversal uses full policy')
    if not cases:raise ValueError('empty case list')
    points=expand_grid(cfg.get('grid',{}))
    return dict(version=1,protocol=p,cases=cases,points=[list(x) for x in points],native_directory=str(native))
