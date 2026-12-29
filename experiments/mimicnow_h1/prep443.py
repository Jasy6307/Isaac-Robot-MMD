"""Freeze U443 source windows; build CPU-only, unmodified U4 IK controls."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[var]='1'
import csv,sys,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from bank44 import HERE, ROOT, read,digest,save,np
from pathlib import Path
U=ROOT/'U443'
LIB=ROOT.parent/'mocap_full_20261229'
TABLE=ROOT/'data_review_20261229/tables'
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sources():
    byhash={r['SHA256']:r for r in rows(LIB/'unique.csv')}
    index={}
    for name in ('U43dev','U43extra','U43blind','U44pilot'):
        for k,m in read(ROOT/name/'manifest.json').items():
            src=m['original'];r=byhash[src['sha256']]
            corrected=float(src.get('raw_fps',r['源帧频']))!=float(r['源帧频'])
            i,l=(int(r['选段起点30Hz']),round(30*float(r['选段秒数']))) if corrected else (m['start'],m['steps'])
            x=ROOT/name/(k+'.npz')
            assert digest(x)==m['ref_hash']
            index[k]=dict(name=m['name'],group='historical' if k[0] in 'HKV' else 'retained',row=r,start=i,steps=l,corrected=corrected,old=str(x),old_hash=m['ref_hash'],pilot=False)
    assert {k for k,v in index.items() if v['corrected']}==set('C02 C03 C11 D04 A23'.split())
    assert len(index)==109
    for prefix,f in [('N','candidates300'),('X','reserve60')]:
        for meta in rows(TABLE/(f+'.csv')):
            k=prefix+meta['序号'].zfill(3);r=byhash[meta['SHA256']]
            g={'训练候选':'train','验证候选':'validation','盲测候选':'blind'}[meta['用途']]
            index[k]=dict(name=meta['主类']+' '+r['编号'],group=g,category=meta['主类'],family=meta['隔离组'],row=r,start=int(meta['30Hz起点']),steps=int(meta['主动步数']),corrected=False,pilot=bool(meta['建议先查']))
    assert len(index)==len({v['row']['SHA256'] for v in index.values()})==469
    for k,d in index.items():
        r=d['row'];path=LIB/r['归一化相对路径']
        assert digest(LIB/r['BVH相对路径'])==r['SHA256']
        suffix='_60hz' if 'normalized_60hz/' in r['归一化相对路径'] else ''
        cache=read(LIB/('source'+suffix)/r['动作库']/(r['编号']+'.json'))
        d['input_hash']=digest(path)
        assert cache['norm_sha256']==d['input_hash'] and cache['fps']==int(r['源帧频'])
        with np.load(path) as a:
            i=d['start'];j=i+d['steps'];ix=a['source_indices']
            d.update(first=int(ix[i]),last=int(ix[j]))
    return index

def sample(d):
    path=LIB/d['row']['归一化相对路径']
    assert digest(path)==d['input_hash']
    s=slice(d['start'],d['start']+d['steps']+1)
    with np.load(path) as a:return a['p'][s],a['heights'][s]
def seed(job):
    k,d=job
    from src.u4_ik import fit,torch
    from src.u4_check import audit
    torch.set_num_threads(1)
    path=U/'seed'/(k+'.npz')
    if path.with_suffix('.json').exists():
        assert read(path.with_suffix('.json'))['ref_hash']==digest(path)
        return k,'cached'
    arr,qa=fit(*sample(d))
    audit(arr,qa)
    with path.open('xb') as f:np.savez(f,**arr)
    save(path.with_suffix('.json'),dict(qa=qa,ref_hash=digest(path)))
    return k,'/'.join(qa['warnings']) or 'ok'
def batch(fn,jobs,n):
    start=time.time()
    with ProcessPoolExecutor(max_workers=n) as pool:
        pending={pool.submit(fn,j):j[0] for j in jobs}
        for i,res in enumerate(as_completed(pending),1):
            try:line=res.result()
            except Exception:
                traceback.print_exc();line=(pending[res],'EXCEPTION')
            print(time.strftime('%H:%M:%S'),round(time.time()-start,1),i,len(jobs),*line,flush=True)
if __name__=='__main__':
    U.mkdir(exist_ok=True)
    (U/'seed').mkdir(exist_ok=True)
    plan=U/'sources.json'
    if not plan.exists():save(plan,sources())
    data=read(plan)
    # The original 104 uncorrected sources retain their cache for comparison only.
    jobs=[(k,d) for k,d in data.items() if d['corrected'] or d['pilot'] or 'old' not in d]
    jobs.sort(key=lambda j:(not j[1]['corrected'],not j[1]['pilot']))
    batch(seed,jobs if len(sys.argv)<3 else jobs[:int(sys.argv[2])],int(sys.argv[1]))
