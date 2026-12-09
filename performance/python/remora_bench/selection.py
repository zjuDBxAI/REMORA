"""Observed recall-bin and Pareto point selection from the existing percent-grid implementation."""

def hits(recall):return round(float(recall)*100000)

def bucket(recall):return min(99,hits(recall)//1000)

def dense_points(rows,metric,higher,minimum):
    """Retain true Pareto points plus observed-bin representatives/gap anchors."""
    eligible=[r for r in rows if float(r['recall_at_10'])>=minimum]
    if not eligible:return []
    key=lambda r:(r['quantizer'],r['variant'],int(r['beam']),int(r['rerank']))
    result={};best=float('-inf') if higher else float('inf')
    for row in sorted(eligible,key=lambda r:(-float(r['recall_at_10']),-float(r[metric]) if higher else float(r[metric]))):
        value=float(row[metric])
        if (value>best) if higher else (value<best):result[key(row)]=row;best=value
    choose=lambda part:(max if higher else min)(part,key=lambda r:float(r[metric]))
    for k in sorted({bucket(r['recall_at_10']) for r in eligible}):
        if not any(bucket(r['recall_at_10'])==k for r in result.values()):
            row=choose([r for r in eligible if bucket(r['recall_at_10'])==k]);result[key(row)]=row
    for _ in range(500):
        ordered=sorted({hits(r['recall_at_10']) for r in result.values()})
        gaps=[(a,b) for a,b in zip(ordered,ordered[1:]) if b-a>1000]
        if not gaps:break
        progress=False
        for left,right in gaps:
            part=[r for r in eligible if left<hits(r['recall_at_10'])<right]
            safe=[r for r in part if right-1000<=hits(r['recall_at_10'])<=left+1000]
            if safe:row=choose(safe)
            else:
                advancing=[r for r in part if hits(r['recall_at_10'])<=left+1000]
                if not advancing:continue
                far=max(hits(r['recall_at_10']) for r in advancing)
                row=choose([r for r in advancing if hits(r['recall_at_10'])>=far-25])
            result[key(row)]=row;progress=True
        if not progress:break
    return sorted(result.values(),key=lambda r:float(r['recall_at_10']))
