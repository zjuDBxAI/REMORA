"""REMORA performance measurements, reporting and plotting."""
import argparse,json,signal
from pathlib import Path

def main():
    p=argparse.ArgumentParser(prog='remora-bench',description=__doc__);s=p.add_subparsers(dest='command',required=True)
    for name in ['plan','run']:
        q=s.add_parser(name);q.add_argument('--config',required=True);q.add_argument('--native-dir')
        if name=='run':q.add_argument('--output',required=True)
    for name in ['report','status','plot','matched-visits']:
        q=s.add_parser(name);q.add_argument('--root',required=True)
        if name=='plot':q.add_argument('--policy',choices=['mean','median','extrema'],default='mean')
        if name in ['report','matched-visits']:q.add_argument('--aggregation',choices=['mean','median'],default='mean')
        if name=='matched-visits':
            q.add_argument('--recall-low',type=float,default=.888);q.add_argument('--recall-high',type=float,default=.902)
            q.add_argument('--qps-gap',type=float,default=.05);q.add_argument('--recall-1b-low',type=float,default=.698);q.add_argument('--recall-1b-high',type=float,default=.702)
    q=s.add_parser('import-config');q.add_argument('--source',required=True);q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command in ['plan','run']:
        from .config import load
        plan=load(a.config,a.native_dir)
        if a.command=='plan':
            print(json.dumps(dict(cases=len(plan['cases']),variants=sum(len(c['variants']) for c in plan['cases']),
                unique_grid_pairs=len(plan['points']),protocol=plan['protocol'],executes_queries=False),indent=2));return
        def stop(signum,frame):raise InterruptedError('signal '+str(signum))
        for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP]:signal.signal(sig,stop)
        from .runner import execute
        print(execute(plan,a.output))
    elif a.command=='report':
        from .report import report
        print('Aggregated configurations:',len(report(a.root,a.aggregation)))
    elif a.command=='matched-visits':
        from .report import matched_visits
        if not 0<=a.qps_gap<1 or not 0<=a.recall_low<=a.recall_high<=1 or not 0<=a.recall_1b_low<=a.recall_1b_high<=1:raise ValueError('invalid matched-visit bounds')
        print(json.dumps(matched_visits(a.root,a.recall_low,a.recall_high,a.qps_gap,(a.recall_1b_low,a.recall_1b_high),a.aggregation),indent=2))
    elif a.command=='plot':
        from .plot import plot
        for path in plot(a.root,a.policy):print(path)
    elif a.command=='import-config':
        from .catalog import import_configs
        print('Imported cases:',import_configs(a.source,a.output))
    else:
        from .io import read
        path=Path(a.root)/'progress.json';print(json.dumps(read(path) if path.exists() else dict(status='PENDING'),indent=2))
