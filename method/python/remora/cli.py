"""Method entry points only: no dataset queue, sweep, timing grid or plotting."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(prog='remora',description=__doc__);subs=p.add_subparsers(dest='command',required=True)
    t=subs.add_parser('train',help='initialize, capture fixed pools and refine one model')
    t.add_argument('--config',required=True);t.add_argument('--output',required=True);t.add_argument('--native-dir')
    e=subs.add_parser('encode',help='encode all database nodes with a selected training checkpoint')
    e.add_argument('--training-root',required=True);e.add_argument('--output')
    x=subs.add_parser('export',help='export model.npz to the native online decoder format')
    x.add_argument('--model',required=True);x.add_argument('--output',required=True);x.add_argument('--include-query-bias',action='store_true')
    s=subs.add_parser('inspect',help='inspect a REMORA model')
    s.add_argument('--model',required=True)
    from .graph_cli import add_parser
    add_parser(subs)
    a=p.parse_args()
    if a.command=='train':
        from .pipeline import train
        print(train(a.config,a.output,a.native_dir))
    elif a.command=='encode':
        from .pipeline import encode
        print(encode(a.training_root,a.output))
    elif a.command=='export':
        from .model import read_model
        from .storage import export_online
        export_online(a.output,read_model(a.model),not a.include_query_bias);print(Path(a.output).resolve())
    elif a.command=='knn':
        from .graph_cli import run
        run(a)
    else:
        from .model import read_model
        m=read_model(a.model);print(json.dumps(dict(variant=m.variant,nodes=m.node_count,dimension=m.dim,groups=m.groups,
            bits_per_vector=m.budget_bits,bytes_per_vector=m.side_bytes_per_node),indent=2))

