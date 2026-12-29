"""Paired regression and matched-time balance diagnostics for frozen U445."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from bank44 import ROOT,read,save,digest
from movie444 import archives
U=ROOT/'U445'

def balance(base,cur,k,plan,a,b,totals):
    with np.load(plan['path']) as f:
        ref=f['x']
        contact=f['contact'].astype(bool)
    x=ref[1:]
    t=np.arange(len(x))[:,None]
    common=t<np.minimum(a['durations'],b['durations'])[None,:]
    land=(contact[1:]&~contact[:-1]).any(1)
    masks={'single':contact[1:].sum(1)==1,
           'upper':np.mean(x[:,np.r_[49:52,60:67,73:80]]**2,axis=1)>=4.,
           'landing':np.convolve(land.astype(int),np.ones(9),mode='full')[:len(x)]>0}
    with np.load(base/(k+'.npz')) as left,np.load(cur/(k+'.npz')) as right:
        assert np.array_equal(left['origins'],right['origins'])
        assert digest(Path(plan['path']))==plan['ref_hash']
        for label,f in zip(('c','new'),(left,right)):
            roots=f['roots']
            delta=np.linalg.norm(roots[:,:,:2]-x[:,None,:2],axis=2)
            speed=np.linalg.norm(roots[:,:,7:9]-x[:,None,12:14],axis=2)
            for phase,mask in masks.items():
                good=common & mask[:,None] & (t<len(x)-60)
                totals[phase,label]+=np.array([good.sum(),delta[good].sum(dtype=float),speed[good].sum(dtype=float)])

def summarize(rows):
    return dict(n=len(rows),c=sum(r['c']>=8 for r in rows),new=sum(r['new']>=8 for r in rows),
        gains=[r['id'] for r in rows if r['c']<8<=r['new']],
        losses=[r['id'] for r in rows if r['new']<8<=r['c']],
        **{k:float(np.mean([r[k] for r in rows])) for rkey in ('c','new')
           for k in (rkey+'_completion',rkey+'_rate',rkey+'_fraction')})

def select(rows):
    chosen=[]
    def take(pool):
        for r in pool:
            if r['id'] not in chosen:
                chosen.append(r['id'])
                return
    diff=lambda r:(r['new']-r['c'],r['new_first']-r['c_first'])
    ranked=sorted(rows,key=diff,reverse=True)
    for cat in ('高速移动','后退侧移','转向','持续单脚支撑','行进摆臂','降速换步'):
        take(r for r in ranked if r['category']==cat)
    for _ in range(2):take(reversed(ranked))
    take(r for r in ranked if r['id'].startswith('fix_'))
    for _ in range(2):take(ranked)
    take(sorted(rows,key=lambda r:r['new_fraction']))
    return chosen

def compare(split,prev,model,manifest):
    base,plan,old,_,_=archives(ROOT/prev/'final')
    cur,p,new,audit,_=archives(U/split/'final')
    assert p==plan and old['model']==read(ROOT/'U444c/locked.json')['sha256'] and new['model']==model
    rows=[]
    totals=defaultdict(lambda:np.zeros(3))
    for k,item in plan.items():
        a,b=old['items'][k],new['items'][k]
        primary=item['group'] in ('retained','train','historical','validation','blind')
        r=dict(id=k,group=item['group'],primary=primary,category=manifest[k.split('_')[1]]['category'],name=item['name'])
        for prefix,v in (('c',a),('new',b)):
            assert len(v['outcomes'])==16 and v['planned']==a['planned']
            r[prefix]=sum(v['outcomes'])
            r[prefix+'_rate']=v['pass_rate']
            r[prefix+'_completion']=v['completed']
            r[prefix+'_fraction']=v['steps']/v['planned']
            r[prefix+'_first']=v['durations'][0]
            r[prefix+'_fail']='|'.join(v['movie']['fail'])
        rows.append(r)
        if primary:balance(base,cur,k,item,a,b,totals)
    with (U/(split+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    main=[r for r in rows if r['primary']]
    assert len(main)==(327 if split=='train' else 81)
    groups={g:summarize([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})}
    categories={g:summarize([r for r in main if r['category']==g]) for g in sorted({r['category'] for r in main})}
    phases={g+'_'+label:dict(n=int(n),xy_cm=100*xy/n,velocity_mps=v/n) for (g,label),(n,xy,v) in totals.items()}
    return dict(overall=summarize(main),groups=groups,categories=categories,phases=phases,
                cmd_error=max(v['cmd_error'] for v in audit['items'].values())),select(main)

if __name__=='__main__':
    manifest=read(ROOT/'U443/library/manifest.json')
    model=read(U/'locked.json')['sha256']
    report={'model':model}
    cuts={}
    for split,prev in [('train','U444c'),('held','U444d')]:
        report[split],cuts[split]=compare(split,prev,model,manifest)
        print(split,report[split]['overall'])
    for tag,ckpt in [('before',read(ROOT/'U444c/locked.json')['sha256']),('final',model)]:
        d=read(U/'dance'/tag/'results.json')['candidate']
        assert d['checkpoint']==ckpt
        report[tag]=dict(active=d['active_steps'],passed=d['passed'])
    save(U/'report.json',report)
    save(U/'cuts.json',cuts)
