"""Cross-source deduplication and nonoverlapping, motion-rich 30 Hz windows."""
from pool46 import *
import duplicate443 as dup

def extra(pool):
    found={}
    for k,d in pool.items():
        r=d['row']
        if r['源信号提示'] or r['分类提示']=='低位或环境交互':continue
        with np.load(LIB/r['归一化相对路径']) as f:
            p=f['p'].astype(float)
            h=f['heights']
            ix=f['source_indices']
        if len(p)<215:continue
        n=105
        yaw=np.unwrap(np.arctan2(*(p[:,3]-p[:,10])[:,[0,1]].T))
        speed=np.linalg.norm(np.gradient(p[:,0,:2],axis=0),axis=-1)*30
        arms=p[:,[9,16]]-p[:,[7,14]]
        def vector(i,n):
            a=slice(i,i+n+1)
            return np.array([speed[a].mean(),speed[a].std(),np.ptp(yaw[a])*.6,
                np.ptp(p[a,0,2])*4,arms[a].std(0).sum(),np.ptp(h[a],axis=0).sum()*2,
                (h[a]>.05).mean(),(speed[i]-speed[i+n])*.4])
        base=vector(d['start'],d['steps'])
        choices=[]
        for i in range(3,len(p)-n-3,12):
            if not (i+n+6<d['start'] or d['start']+d['steps']+6<i):continue
            z=vector(i,n)
            if not np.isfinite(z).all() or z[0]>4.8 or z[2]>3.8 or z[3]>2.5:continue
            if speed[i:i+n].max()>6 or min(h[i+n])>.04 or min(h[i])>.06:continue
            if z[0]+z[4]+z[5]<.28:continue
            score=np.linalg.norm(base-z)+z[4]*.45+z[3]*.2+.4*z[2]-.4*speed[i+n]
            choices.append((score,i))
        if choices:
            score,i=max(choices)
            found['R'+k[1:]]=dict(d,start=i,steps=n,first=int(ix[i]),last=int(ix[i+n]),rank=score)
    save(W/'extra.json',found)
    return found

def compare(pool):
    old=prior()
    data={**old,**pool}
    keys=list(data)
    vectors=[]
    for k,d in data.items():vectors.append(dup.features(dup.read(k,d)))
    print('compare',len(keys),flush=True)
    score,m=dup.match(tuple(np.stack(col) for col in zip(*vectors)))
    matches=dup.limits(m,dup.REVIEW)
    matches|=matches.T.copy()
    result={k:[keys[j] for j in np.where(matches[i])[0] if j!=i] for i,k in enumerate(keys) if k not in old}
    save(W/'neighbors.json',result)
    print('review',sum(bool(v) for v in result.values()),'vs history',sum(bool(set(v)&old.keys()) for v in result.values()))
if __name__=='__main__':
    pool=read(W/'pool.json')
    add=extra(pool)
    print('extra',len(add),flush=True)
    compare({**pool,**add})
