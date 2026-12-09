"""Small stdlib-only I/O and provenance helpers."""
from pathlib import Path
import csv,datetime,hashlib,json,os,re,struct

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w') as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(path,data):
    data=list(data);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    fields=list(dict.fromkeys(k for row in data for k in row))
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data);f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()
def fingerprint(path):
    p=Path(path).resolve();s=p.stat()
    return dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def shape(path,allow_distances=False):
    with Path(path).open('rb') as f:header=f.read(8)
    if len(header)!=8:raise ValueError('truncated matrix '+str(path))
    n,d=struct.unpack('<II',header)
    expected={8+n*d*4}
    if allow_distances:expected.add(8+n*d*8)
    if not n or not d or Path(path).stat().st_size not in expected:raise ValueError('invalid matrix '+str(path))
    return n,d
def slug(name,allow_dot=False):
    pattern='[A-Za-z0-9_.-]+' if allow_dot else '[A-Za-z0-9_-]+'
    if not isinstance(name,str) or name in ['.','..'] or not re.fullmatch(pattern,name):raise ValueError('invalid name '+str(name))
    return name
def unique_size(paths):
    seen={}
    for p in paths:
        if p:
            s=Path(p).stat();seen[s.st_dev,s.st_ino]=s.st_size
    return sum(seen.values())

def cpus_for_workers(threads,requested=None):
    allowed=os.sched_getaffinity(0)
    cpus=list(requested) if requested is not None else sorted(allowed)
    if len(set(cpus))!=len(cpus) or not set(cpus)<=allowed:raise ValueError('CPU list outside current affinity or duplicated')
    physical={};chosen=[]
    for cpu in cpus:
        root=Path('/sys/devices/system/cpu')/('cpu'+str(cpu))/'topology'
        key=((root/'physical_package_id').read_text().strip(),(root/'core_id').read_text().strip())
        if key in physical:
            if requested is not None:raise ValueError('CPU list contains SMT siblings')
            continue
        physical[key]=cpu;chosen.append(cpu)
        if requested is None and len(chosen)==threads:break
    if len(chosen)!=threads:raise ValueError('one distinct physical CPU per query worker is required')
    return chosen
