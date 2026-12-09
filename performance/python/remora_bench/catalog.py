"""Convert existing experiment-1 dataset configs without starting their controllers."""
from pathlib import Path
from .io import read,save

def import_configs(source,output):
    source=Path(source).resolve();cases=[];sources=[]
    for path in sorted(source.glob('*/config.json')):
        data=read(path)
        if 'experiments' not in data:continue
        for item in data['experiments']:
            c=item['config'];kind=c['primary_kind'];q=item['quantizer']
            case=dict(dataset=data.get('dataset',path.parent.name),quantizer=q,primary_kind=kind,
                **{k:c[k] for k in ['base','graph','model','codes','queries','truth','cache_queries']},
                profile_queries=c.get('profile_queries',data.get('warmup_offset',9900)),recall_floor=data.get('minimum_recall',.7),
                cache=dict(mode='all-fp32',graph_storage=c.get('graph_storage','resident')),
                variants=[dict(name='vanilla',role='baseline'),dict(name='remora',role='remora',
                    ji_model=str(Path(c['refiner_source_root'])/'online.bin'),ji_codes=str(Path(c['refiner_source_root'])/'side.codes'))])
            if c.get('offsets'):case['offsets']=c['offsets']
            if c.get('binary_family')=='1b':
                # Preserve the original per-variant profiles. Shared neutral profiles can be configured explicitly.
                for variant in case['variants']:
                    key=c['method']+('-remora' if variant['role']=='remora' else '')
                    variant['cache']=dict(source=c['vector_cache_roots'][key],
                        adjacency_mib=c['adjacency_cache_mib'][key],adjacency_source=c['adjacency_cache_roots'][key])
                case['cache'].update(mode='profiled-fp32',source=case['variants'][0]['cache']['source'])
            cases.append(case)
        sources.append(str(path))
    if not cases:raise ValueError('no compatible experiment configs under '+str(source))
    cfg=dict(native_directory='../build',protocol=dict(timing_mode='online',threads=8,cpus=None,
        memory_limit_gib=256,reserve_gib=8,queries=10000,screen_queries=2000,warmup_queries=100,repeats=3,
        selection='percent-frontiers',lock_memory=False),grid=dict(preset='short-dense'),cases=cases,
        imported_sources=sources,note='Input references only. New timings require an explicit run; no historical QPS values are reused.')
    save(output,cfg);return len(cases)
