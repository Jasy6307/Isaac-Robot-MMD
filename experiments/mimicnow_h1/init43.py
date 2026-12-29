"""Kinematic seeds for extended training and the independent test split."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from u4_prepare import root,read,write
from concurrent.futures import ProcessPoolExecutor
import sys, numpy as np
from pathlib import Path

def window(p,h):
    """One contiguous, real-time window, favoring motion, turning, braking and a low-speed finish."""
    from src.u4_ik import smooth,norm
    width=min(120,len(p)-1)
    assert width>=30
    if width==len(p)-1:return 0,width
    root=smooth(p[:,0,:2],1.5)
    v=norm(np.gradient(root,axis=0))*30.
    rate=np.abs(np.gradient(smooth(np.unwrap(np.arctan2(-(p[:,3,0]-p[:,10,0]),p[:,3,1]-p[:,10,1])),2.)))*30
    brake=np.maximum(0.,np.r_[np.zeros(6),v[:-6]-v[6:]]-.08)
    activity=np.minimum(v,2.2)*.9+np.minimum(rate,3.)*.45+brake*1.4
    avg=np.convolve(activity,np.full(width+1,1/(width+1)),mode='valid')
    quiet=np.minimum(h.max(1),.25)*1.8
    cost=.22*v[:-width]+.6*v[width:]+.45*quiet[:-width]+quiet[width:]-avg
    return int(cost.argmin()),width

def one(task):
    import torch
    torch.set_num_threads(1)
    from src.u4_ik import fit
    from src.u4_check import audit
    from src.motion_library import digest
    source,out,k,original=task
    f=source/(k+'.npz')
    dst=out/(k+'.npz')
    if (out/(k+'.json')).exists():
        r=read(out/(k+'.json'))
        assert r['ref_hash']==digest(dst) and r['input_hash']==digest(f)
        return r
    with np.load(f) as a:
        i,w=window(a['p'],a['heights'])
        p=a['p'][i:i+w+1]
        h=a['heights'][i:i+w+1]
        try:
            arr,qa=fit(p,h)
        except ValueError as exc:
            if 'zero-size array to reduction' not in str(exc):raise
            # A locally drifting floor can leave no stance pairs in the old
            # initializer. Estimate a local baseline solely for the seed.
            from ground43 import contacts
            from src.u4_ik import smooth
            support,h0,_,flight,_=contacts(smooth(p,1.2),h,True)
            arr,qa=fit(p,np.where(support,0.,h0))
            arr['heights']=h*qa['scale']
            qa['reinitialized']=True
    audit(arr,qa)
    np.savez(dst,**arr)
    r=dict(original=original,name=original['name'],source=original['source'],url=original['url'],start=i,steps=w,
           qa=qa,input_hash=digest(f),ref_hash=digest(dst))
    write(out/(k+'.json'),r)
    print(k,i,w,qa['warnings'],flush=True)
    return r

if __name__=='__main__':
    test='--new' in sys.argv
    path=root/('U43testsource' if test else 'U43source')
    out=root/('U43testseed' if test else 'U43seed')
    out.mkdir(exist_ok=True)
    items=[(path/tag,out,k,m) for tag in ('CMU','STYLE') for k,m in read(path/tag/'manifest.json').items()]
    assert len(items)==(16 if test else 32)
    with ProcessPoolExecutor(max_workers=5) as pool:
        bank={t[2]:r for t,r in zip(items,pool.map(one,items))}
    write(out/'manifest.json',bank)
    print('Prepared',len(bank),'seeds')
