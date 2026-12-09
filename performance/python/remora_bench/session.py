"""One persistent native worker; command setup and index loading are outside timing."""
from pathlib import Path
import os,subprocess,time
from .io import read,rows,save,utc,fingerprint

def check_cache(case,cache):
    if cache['mode']!='profiled-fp32':return
    source=Path(cache['source']);signature=(source/'hot-vectors.fbin.signature').read_text()
    if (source/'rerank-ranked-ids.ibin.signature').read_text()!=signature:raise ValueError('ranked IDs and FP32 cache provenance differ')
    entries={}
    for line in signature.splitlines():
        fields=line.rsplit(' ',2)
        if len(fields)==3 and fields[1].isdigit() and fields[2].lstrip('-').isdigit():
            entries[str(Path(fields[0]).resolve())]=(int(fields[1]),int(fields[2]))
    for key in ['graph','model','codes','base','cache_queries']:
        current=fingerprint(case[key]);expected=entries.get(current['path'])
        if expected!=(current['bytes'],current['mtime_ns']):raise ValueError('cache profile does not match frozen '+key)
    if cache.get('adjacency_mib',0) and not (Path(cache['adjacency_source'])/'signature').read_text().startswith(signature):
        raise ValueError('adjacency and vector profiles differ')

class Session:
    def __init__(self,plan,case,variant,folder,offsets,mode=None):
        self.plan,self.case,self.variant=plan,case,variant;self.folder=Path(folder);self.child=None;self.log=None
        self.folder.mkdir(parents=True,exist_ok=True);p=plan['protocol'];cache=dict(case['cache'],**variant.get('cache',{}))
        check_cache(case,cache)
        self.mode=mode or p['timing_mode']
        a=['taskset','-c',','.join(map(str,p['cpus'])),str(Path(plan['native_directory'])/'remora_benchmark'),
            '--primary-kind',case['primary_kind'],'--method',variant['name'],
            '--graph',case['graph'],'--offsets',str(offsets),'--model',case['model'],'--codes',case['codes'],
            '--base',case['base'],'--queries',case['queries'],'--truth',case['truth'],'--train-queries',case['cache_queries'],
            '--output',str(self.folder),'--threads',str(p['threads']),'--profile-threads',str(p['threads']),
            '--profile-queries',str(case['profile_queries']),'--warmup-queries',str(p['warmup_queries']),
            '--profile-beam','200','--profile-rerank','200','--memory-limit-gib',str(p['memory_limit_gib']),
            '--reserve-gib',str(p['reserve_gib']),'--lock-memory',str(int(p['lock_memory'])),
            '--cache-mode',cache['mode'],'--graph-storage',cache['graph_storage'],'--search-engine','queue',
            '--timing-mode',self.mode,'--phase-timing','0','--remora-kernel',variant['kernel'],
            '--remora-policy',variant['remora_policy'],'--parity-queries',str(p['parity_queries']),
            '--screen-queries',str(p['screen_queries']),'--screen-stride',str(p['screen_stride'])]
        if variant.get('ji_model'):a+=['--ji-model',variant['ji_model'],'--ji-codes',variant['ji_codes']]
        if cache.get('source'):a+=['--vector-cache-source',cache['source']]
        if cache.get('max_rows') is not None:a+=['--max-cache-rows',str(cache['max_rows'])]
        if cache.get('adjacency_mib',0):a+=['--adjacency-cache-mib',str(cache['adjacency_mib']),'--adjacency-cache-directory',cache['adjacency_source']]
        save(self.folder/'command.json',dict(command=a,utc=utc()))
        for name in ['ready.json','timing-parity.json','workspace-final.json']:(self.folder/name).unlink(missing_ok=True)
        self.log=(self.folder/'native.log').open('a')
        env=dict(os.environ,OMP_NUM_THREADS='1',OMP_THREAD_LIMIT=str(p['threads']),MKL_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',MALLOC_ARENA_MAX='16',CUDA_VISIBLE_DEVICES='')
        try:
            self.child=subprocess.Popen(a,stdin=subprocess.PIPE,stdout=self.log,stderr=subprocess.STDOUT,text=True,env=env)
            self.wait(self.folder/'ready.json');self.ready=read(self.folder/'ready.json')
            if self.ready['timing_mode']!=self.mode:raise ValueError('native timing mode differs')
            if p['parity_queries'] and self.mode=='online':
                self.send('timing-parity');self.wait(self.folder/'timing-parity.json')
        except BaseException:self.close(error=True);raise

    def send(self,text):self.child.stdin.write(text+'\n');self.child.stdin.flush()
    def wait(self,path):
        started=time.monotonic()
        while not Path(path).exists():
            if self.child.poll() is not None:raise RuntimeError(f'Native exit {self.child.returncode}: {self.folder}/native.log')
            if time.monotonic()-started>self.plan['protocol']['timeout_seconds']:raise TimeoutError(str(path))
            time.sleep(.05)
    def measure(self,beam,rerank,repeat,count,phase=False):
        token=f'L{beam}-R{rerank}-rep{repeat}-n{count}'+('-phase' if phase else '')
        prefix=self.folder/'raw'/token;marker=Path(str(prefix)+'.complete')
        if not marker.exists():
            self.send('phase-timing-on' if phase else 'phase-timing-off')
            self.send(f'{beam},{rerank},{repeat},{token},{count}');self.wait(marker)
        part=rows(str(prefix)+'.metrics.csv')
        if len(part)!=1:raise ValueError('one native metrics row expected')
        r=part[0]
        if (int(r['beam']),int(r['effective_rerank']),int(r['repeat']),int(r['queries']))!=(beam,rerank,repeat,count):raise ValueError('point metadata differs')
        if r['timing_mode']!=self.mode or int(r['phase_timing'])!=int(phase):raise ValueError('timing boundary differs')
        return dict(r,metrics_path=str(prefix)+'.metrics.csv')
    def close(self,error=False):
        if self.child is not None:
            try:
                if self.child.poll() is None:
                    if error:self.child.terminate()
                    else:self.send('quit')
                try:self.child.wait(timeout=10)
                except subprocess.TimeoutExpired:self.child.kill();self.child.wait()
                if not error and self.child.returncode:raise RuntimeError('native failed during shutdown')
            finally:self.child=None
        if self.log is not None:self.log.close();self.log=None
