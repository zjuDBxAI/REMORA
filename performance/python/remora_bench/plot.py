"""Dataset panels for measured QPS/latency curves and five-part memory bars."""
from pathlib import Path
import math
from .io import rows

def plot(output,policy='mean'):
    if policy!='mean':raise ValueError('plot policy must use the arithmetic mean across three repeats')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(output).resolve();source=root/'report/curve-points.csv';points=rows(source)
    if not points:return []
    datasets=list(dict.fromkeys(r['dataset'] for r in points));quantizers=sorted({r['quantizer'] for r in points})
    palette=plt.get_cmap('tab10');colors={name:palette(i%10) for i,name in enumerate(quantizers)}
    columns=min(3,len(datasets));nr=math.ceil(len(datasets)/columns);dest=root/'report/figures';dest.mkdir(parents=True,exist_ok=True);files=[]
    for metric,label in [('qps','QPS'),('p50_ms','P50 latency (ms)'),('p95_ms','P95 latency (ms)'),('p99_ms','P99 latency (ms)')]:
        fig,axs=plt.subplots(nr,columns,figsize=(5*columns,3.6*nr),squeeze=False)
        legend={}
        for ds,ax in zip(datasets,axs.flat):
            local=[r for r in points if r['dataset']==ds and r['plot_policy']==policy and r['plot_metric']==metric]
            for q,v in sorted({(r['quantizer'],r['variant']) for r in local}):
                curve=sorted([r for r in local if (r['quantizer'],r['variant'])==(q,v)],key=lambda r:float(r['recall_at_10']))
                role=curve[0]['role'];name=q+' / '+v
                line,=ax.plot([100*float(r['recall_at_10']) for r in curve],[float(r[metric]) for r in curve],
                    color=colors[q],linestyle='-' if role=='remora' else '--',marker='o',markersize=2.5,linewidth=1.4,label=name)
                legend[name]=line
            ax.set_title(ds);ax.set_xlabel('Recall@10 (%)');ax.set_ylabel(label);ax.grid(alpha=.25)
        for ax in list(axs.flat)[len(datasets):]:ax.set_visible(False)
        mode=points[0]['timing_mode'];fig.suptitle('Query timing: '+mode+'; QPS policy: '+policy)
        fig.legend(list(legend.values()),list(legend),loc='lower center',ncol=min(5,max(1,len(legend))),fontsize=7)
        fig.tight_layout(rect=(0,.14,1,.95))
        prefix=dest/(metric+'-'+policy)
        for ext in ['pdf','svg','png']:
            path=str(prefix)+'.'+ext;fig.savefig(path,dpi=200);files.append(path)
        plt.close(fig)
    memory=rows(root/'report/memory-index.csv')
    if memory:
        labels=[('graph_bytes','Graph'),('primary_code_bytes','Primary codes'),('refiner_code_bytes','Residual codes'),
            ('codebooks_transform_bytes','Codebooks / transform'),('runtime_including_cache_bytes','Runtime + caches')]
        fig,axs=plt.subplots(nr,columns,figsize=(5*columns,3.8*nr),squeeze=False)
        for ds,ax in zip(datasets,axs.flat):
            part=[r for r in memory if r['dataset']==ds and r['memory_stack_valid']=='True']
            x=list(range(len(part)));base=[0.]*len(part)
            for field,name in labels:
                values=[int(r[field])/2**30 for r in part];ax.bar(x,values,bottom=base,label=name)
                base=[a+b for a,b in zip(base,values)]
            ax.set_xticks(x);ax.set_xticklabels([r['quantizer']+'\n'+r['variant'] for r in part],rotation=70,ha='right',fontsize=6)
            ax.set_title(ds);ax.set_ylabel('Peak RSS components (GiB)')
        for ax in list(axs.flat)[len(datasets):]:ax.set_visible(False)
        handles,names=axs.flat[0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',ncol=3,fontsize=8)
        fig.tight_layout(rect=(0,.12,1,1));path=dest/'memory-components.pdf';fig.savefig(path);plt.close(fig);files.append(str(path))
    return files
