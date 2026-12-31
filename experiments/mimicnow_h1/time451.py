"""Measure productive elapsed time to each check and compare the independent repeat."""
import numpy as np
from bank44 import read,save,digest,ROOT
from datetime import datetime
D=ROOT/'U451'
P=ROOT/'U450'
def stamp(p):return p.stat().st_mtime
def score(x):
    return dict(total=sum(v['pass_rate']>=.5 for v in x.values()),rate=float(np.mean([v['pass_rate'] for v in x.values()])),
        completion=float(np.mean([v['completed'] for v in x.values()])),steps=float(np.mean([v['steps'] for v in x.values()])))
def main():
    totals=read(P/'time.json')['totals']
    rows=[]
    stamps=sorted(stamp(p) for p in D.glob('pid_*.txt'))
    initial=read(P/'Cplus/check0480.json')
    prev=initial
    elapsed=0.
    start=stamps[0]
    for it in range(600,1921,120):
        ck=D/f'policy{it:04}.pt'
        if not ck.exists():break
        t=stamp(ck)
        start=max([start]+[x for x in stamps if x<t])
        assert t>start
        current=read(D/f'check{it:04}.json')
        assert list(current)==list(initial) and len(current)==327
        elapsed+=t-start
        rows.append(dict(step=it,**score(current),seconds=t-start,elapsed=elapsed,cumulative=totals['C']['seconds']+elapsed,
            gains=sum(prev[k]['pass_rate']<.5<=v['pass_rate'] for k,v in current.items()),
            losses=sum(v['pass_rate']<.5<=prev[k]['pass_rate'] for k,v in current.items())))
        prev=current
        start=t
    report=dict(historical=totals,initial=score(initial),rows=rows)
    if rows:print(rows[-1])
    if (D/'locked.json').exists():
        lock=read(D/'locked.json')
        r=read(D/'result.json')
        assert digest(D/f"policy{lock['step']:04}.pt")==lock['sha256']
        assert len(rows)==12 and all(r['checks'][str(x['step'])]['total']==x['total'] for x in rows)
        report.update(selected=lock['step'],sps=r['sps'],min_free=r['free_pct'])
        assert len(read(D/'meta.json'))==327
        steps={}
        import json
        for line in (D/'coverage.jsonl').read_text().splitlines():
            v=json.loads(line)
            a=np.array(v['slots'])
            assert a.shape==(327,3) and int(a.sum())==22016*24
            steps[v['step']]=a.sum(1)
        assert sorted(steps)==list(range(481,1921))
        report['samples']=int(sum(steps.values()).sum())
        assert min(sum(steps.values()))>0
    repeat=D/'repeat600'
    if (repeat/'result.json').exists():
        import torch
        a,b=[read(where/'check0600.json') for where in [D,repeat]]
        assert list(a)==list(b) and read(D/'resets0481.json')==read(repeat/'resets0481.json')
        x,y=[torch.load(where/'policy0600.pt',map_location='cpu',weights_only=True) for where in [D,repeat]]
        assert x['resume_sha256']==y['resume_sha256']==read(P/'Cplus/locked.json')['sha256']
        report['repeat']=dict(**score(b),seconds=stamp(repeat/'policy0600.pt')-stamp(repeat/'pid.txt'),
            sps=read(repeat/'result.json')['sps'],first_sps=round(120*22016*24/sum(read(D/'result.json')['timings'][:120])),
            flipped=[k for k in a if (a[k]['pass_rate']>=.5)!=(b[k]['pass_rate']>=.5)],
            exact_check=a==b,**{part+'_max_delta':max(float((v-y[part][k]).abs().max()) for k,v in x[part].items()) for part in ['model','critic']})
        print(report['repeat'])
    save(D/'time.json',report)
if __name__=='__main__':main()
