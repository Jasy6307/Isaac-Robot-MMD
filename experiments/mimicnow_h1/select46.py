"""Freeze reference-only choices without reading any policy scores."""
from audit46 import features,classify
from pool46 import *
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.cluster.vq import kmeans2
import shutil,csv
L=W/'library'
def protected():
    # Include even the U443 diagnostic ID. Failed candidates are file-excluded separately.
    def f(v):return v['original']['dataset']+'_'+v['source'].rsplit('_',1)[0]
    train={f(v) for v in read(W/'old.json').values()}
    seen={f(v) for v in read(ROOT/'U443/library/manifest.json').values()}
    for rel in ['U450/fresh','U452/novel']:
        seen.update(v['row']['动作库']+'_'+v['row']['编号'].rsplit('_',1)[0] for v in read(ROOT/rel/'manifest.json').values())
    return train,seen
targets={'高速移动':110,'动态换重':85,'单脚支撑':80,'转向与方向切换':75,'落脚制动':65,'大幅上身运动':70,'全身与手势':70,'跳跃与落地':50,'特殊步态':40,'低姿态运动':28}
def collect():
    neighbors=read(W/'neighbors.json')
    data={**read(W/'pool.json'),**read(W/'extra.json')}
    old=prior()
    fam={v['row']['动作库']+'_'+v['row']['编号'].rsplit('_',1)[0] for v in old.values()}
    cache=W/'candidates.json'
    valid=read(cache) if cache.exists() else {}
    counts=Counter()
    for path in sorted((W/'qa').glob('*.json')):
        k=path.stem
        if k in valid:
            v=valid[k]
            tag=classify(v['features'],data[k]['row'])
            v.update(tag=tag,category=tag,name=tag+' '+v['source'])
            continue
        d=data[k];r=d['row']
        a=read(path)
        if a['status']!='ok':
            counts['qa']+=1
            continue
        if old.keys()&set(neighbors[k]):
            counts['history']+=1
            continue
        if '归零' in r['源信号提示'] or '异常' in r['源信号提示']:
            counts['signal']+=1
            continue
        m=a['clip'];q=m['qa']
        sub=read(W/'sub'/(k+'_'+m['run']+'.json'))
        assert not sub['above_1mm'] and sub['ref_hash']==m['ref_hash']==digest(Path(m['path']))
        assert not q['warnings'] and q['false_air']==0 and q['step_speed_ratio']<=1.00001
        f=features(m['path'],d['steps'])
        if f['speed']<.06 and f['arms']<.5 and f['lean']<8:
            counts['static']+=1
            continue
        tag=classify(f,r)
        assert m.pop('source')==r['SHA256']
        valid[k]=dict(name=tag+' '+r['编号'],source=r['编号'],original=dict(dataset=r['动作库'],sha256=r['SHA256'],description=r['描述'],source=r['编号'],raw_fps=int(r['源帧频']),normalized=r['归一化相对路径'],bvh=r['BVH相对路径']),
          family=d['family'],new_family=d['family'] not in fam,tag=tag,category=tag,native_steps=d['steps'],first=d['first'],last=d['last'],start=d['start'],
          input_hash=d['input_hash'],features=f,samples=sub['samples'],initial=r['爱音初筛'],**m)
    valid=dict(sorted(valid.items()))
    save(cache,valid)
    print('eligible',len(valid),'excluded',counts,flush=True)
    return valid
def clean(valid):
    neighbors=read(W/'neighbors.json')
    def quality(k):
        v=valid[k];q=v['qa']
        return (k[0]=='R',len(neighbors[k]),q['native_slip_mps']+.1*(1-q['native_id'])+.01*q['native_rms_cm'],k)
    keep={}
    for k in sorted(valid,key=quality):
        if re.search(r'\bsit\b|seated|laying down|lying down|lean against|driving|playing piano|push.?up|swimming|breast stroke|fly stroke|free style',valid[k]['original']['description'],re.I):continue
        if not keep.keys()&set(neighbors[k]):keep[k]=valid[k]
    print('dedup',len(keep),'unique sources',len({v['original']['sha256'] for v in keep.values()}),'unseen family',sum(v['new_family'] for v in keep.values()),Counter(v['tag'] for v in keep.values()),flush=True)
    return keep

def cluster(pool):
    keys=sorted(pool)
    x=np.array([list(pool[k]['features'].values()) for k in keys])
    z=np.clip((x-np.median(x,axis=0))/np.maximum(x.std(0),.001),-3,3)
    centers,idx=kmeans2(z,36,minit='++',seed=460,iter=30)
    for k,c in zip(keys,idx):pool[k]['cluster']=int(c)
    return dict(zip(keys,z))

def split(pool):
    # Hold out families as units. Penalize broad shifts in category mix and duplicate sources.
    vec=cluster(pool)
    family=defaultdict(list)
    for k,v in sorted(pool.items()):family[v['family']].append(k)
    train,seen_before=protected()
    unseen=family.keys()-seen_before
    def unique(keys):return len({pool[k]['original']['sha256'] for k in keys})
    def reserve(fams,offset):
        rng=random.Random(460+offset)
        capacity={f:min(12,unique(family[f])) for f in fams}
        best=None
        for i in range(1600):
            f=sorted(fams)
            rng.shuffle(f)
            keys=[];chosen=[]
            for name in f:
                chosen.append(name);keys+=family[name]
                if sum(capacity[t] for t in chosen)>=104:break
            if sum(capacity[t] for t in chosen)<100:continue
            hist=Counter(pool[k]['tag'] for k in keys)
            penalty=sum(abs(hist[t]/len(keys)-n/673) for t,n in targets.items())
            penalty+=max(0,len(keys)-110)*.013+sum(1 for t in targets if hist[t]==0)*.09
            penalty+=max(0,12-len(chosen))*.02
            if offset==0:penalty+=.002*sum(not pool[k]['new_family'] for k in keys)
            if best is None or penalty<best[0]:best=penalty,chosen
        assert best
        return set(best[1])
    blind=reserve(unseen,0)
    val=reserve(family.keys()-blind-train,1)
    result={}
    for group,groups,n in [('blind',blind,100),('validation',val,100),('train',family.keys()-blind-val,673)]:
        keys=sorted(k for f in groups for k in family[f])
        assert len(keys)>=n
        Z=np.stack([vec[k] for k in keys])
        dist=cdist(Z,Z)
        tags=[pool[k]['tag'] for k in keys]
        avail=Counter(tags)
        count=Counter();seen=Counter();fam=Counter();cl=Counter()
        closest=np.ones(len(keys))*3
        for _ in range(n):
            def rank(i):
                k=keys[i];v=pool[k];t=tags[i]
                quota=max(1,targets[t]*n/673)
                need=min(1,(quota-count[t])/quota)
                q=v['qa']
                return (not seen[v['original']['sha256']],count[t]<quota,
                    need+min(3,closest[i])*.27+.45/(1+cl[v['cluster']])-.018*fam[v['family']]-.45*q['native_slip_mps']+.15*q['native_id']-.05*(k[0]=='R'))
            i=max((i for i,k in enumerate(keys) if k not in result and (group=='train' or fam[pool[k]['family']]<12)),key=rank)
            k=keys[i];v=pool[k]
            closest=np.minimum(closest,dist[i])
            count[tags[i]]+=1;seen[v['original']['sha256']]+=1;fam[v['family']]+=1;cl[v['cluster']]+=1
            result[k]=dict(v,split=group)
        assert group=='train' or len(seen)==100
        print(group,len(fam),len(seen),len(cl),count,flush=True)
    return result

if __name__=='__main__':
    if L.exists():raise FileExistsError('U46 is frozen')
    eligible=clean(collect())
    if '--split' in sys.argv:
        result=split(eligible)
        save(W/'selection.json',result)
