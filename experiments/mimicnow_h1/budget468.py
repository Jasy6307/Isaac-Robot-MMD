"""Training-only ranking and retention checks, with predeclared stopping rule."""
from phase468 import U,PARENT,baseline,report as metrics,PREV,BANK,read,digest,np
from bank466 import save
from pathlib import Path
import sys,json
def rank():
    prior=baseline()
    meta=read(PREV/'formal/meta.json')
    rows=[]
    for p in sorted(U.glob('*/progress.json')):
        d=p.parent
        r=read(p)
        assert r['script']==digest(Path(__file__).with_name('train468.py'))
        for i,c in r['checks'].items():
            it=int(i)
            ck=d/f'policy{it:04}.pt'
            assert digest(ck)==c['sha256']
            b=read(d/f'check{it:04}.json')
            assert list(b)==list(prior) and all(v['reps']==24 for v in b.values())
            m=metrics(b,prior,meta)
            assert m==read(d/f'detail{it:04}.json')
            a=m['all'];j=m['跳跃与落地'];s=m['单脚支撑'];l=m['落脚制动']
            good=a['retained']>=964 and a['forgetting_pp']<=1 and a['passed']>=969 and j['passed']>=1 and s['passed']>=109
            value=a['passed']-2*len(a['lost'])+3*j['passed']+2*s['passed']+l['passed']+6*j['progress']
            rows.append(dict(step=it,run=d.name,model=c['sha256'],total=a['passed'],kept=a['retained'],lost=a['lost'],forget=a['forgetting_pp'],
                        jumps=j['passed'],duration=j['progress'],single=s['passed'],brake=l['passed'],eligible=good,value=value))
    rows.sort(key=lambda x:x['step'])
    best=max((v for v in rows if v['eligible']),key=lambda v:v['value'],default=None)
    for v in rows:print({k:v[k] for k in ['step','total','kept','forget','jumps','duration','single','brake','eligible','value']})
    last=rows[-1]
    target=480
    if last['step']>=480:
        target=last['step']
        if last['step']<960 and best==last and last['value']>=rows[-3]['value']+4:target+=240
    print('target',target,'best',best and best['step'])
    if '--lock' in sys.argv:
        assert best and last['step']==target and not (U/'choice.json').exists()
        save(U/'choice.json',dict(selected=best,history=rows,parent=PARENT))
if __name__=='__main__':rank()
