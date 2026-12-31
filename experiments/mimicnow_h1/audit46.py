"""Review old bank vs C1, recompute support, collision and dynamics metrics from saved traces."""
from pool46 import *
from collections import Counter
from reference_viewer.export import HISTORY
import subframe443 as sub
import torch
def features(path,t):
    with np.load(path,allow_pickle=False) as f:
        x=f['x'][:t+1].astype(float)
        sole=f['sole'][:t+1]
        z=sole[...,2].min(2)
        foot=sole.mean(2)
        contact=z<.01
        single=contact.sum(1)==1
        def longest(b):
            a=np.diff(np.r_[0,b.astype(int),0])
            return max(np.where(a==-1)[0]-np.where(a==1)[0],default=0)/30
        v=x[:,12:14]
        s=np.linalg.norm(v,axis=1)
        accel=np.linalg.norm(np.diff(v,axis=0),axis=1)*30
        yaw=np.unwrap(np.arctan2(x[:,6],x[:,3]))
        arms=np.linalg.norm(x[:,[60,61,62,63,73,74,75,76]],axis=1)
        tilt=np.rad2deg(np.arccos(x[:,11].clip(-1,1)))
        gap=np.linalg.norm(np.diff(foot[:,:,:2],axis=1),axis=2)
        vals=dict(speed=np.quantile(s,.95),mean=s.mean(),accel=np.quantile(accel,.95),
            brake=max(0.,np.max(s[:-10]-s[10:])),turn=np.rad2deg(np.ptp(yaw)),
            spin=np.rad2deg(np.quantile(abs(np.diff(yaw))*30,.95)),single=single.mean(),
            duration=max(longest(contact[:,j]&single) for j in (0,1)),
            flight=longest(z.min(1)>.022),lift=z.max(),stride=gap.max(),cadence=(np.diff(contact.astype(int),axis=0)>0).sum()*30/t,
            lean=np.quantile(tilt,.95),arms=np.quantile(arms,.95),height=x[:,2].min(),range=np.ptp(x[:,2]),
            lateral=np.mean(abs(-np.sin(yaw)*v[:,0]+np.cos(yaw)*v[:,1])),
            reverse=np.mean(np.maximum(0,-np.cos(yaw)*v[:,0]-np.sin(yaw)*v[:,1])))
        assert np.isfinite(list(vals.values())).all()
        return {k:round(float(v),5) for k,v in vals.items()}
def classify(v,r):
    text=r['描述'].lower()
    if v['flight']>=.10 or (re.search(r'jump|hop|leap',text) and v['flight']>0):return '跳跃与落地'
    if v['height']<.62 and v['mean']<1.25:return '低姿态运动'
    if v['speed']>=1.50 and v['mean']>=.70:return '高速移动'
    if v['duration']>=.6 and v['lift']>=.08:return '单脚支撑'
    if (v['turn']>=85 or v['spin']>115) and v['mean']>.25:return '转向与方向切换'
    if v['brake']>=.60 and v['speed']>.83:return '落脚制动'
    if v['reverse']>.25 or v['lateral']>.33 or v['cadence']>=2.7 or (r['动作库']=='100STYLE' and v['mean']>.38):return '特殊步态'
    if v['mean']>.33 or v['cadence']>=.9:return '动态换重'
    if v['lean']>=20 or v['arms']>=3.3:return '大幅上身运动'
    return '全身与手势'
def audit():
    torch.set_num_threads(1)
    sub.OUT=W/'subold';sub.OUT.mkdir(exist_ok=True)
    c=ROOT/'C1'
    db=read(ROOT/'U443/library/manifest.json')
    train=read(c/'train/meta.json')
    assert len(train)==327
    items={}
    with np.load(c/'train/references.npz') as b:
        for key,x in zip(train,np.split(b['x'],b['lengths'].cumsum()[:-1]),strict=True):
            k=key.split('_')[1]
            path=c/'references'/(key+'.npz')
            d=db[k]
            assert digest(path)==d['ref_hash']==train[key]['hash']
            r=d['original']
            assert digest(LIB/r['bvh'])==r['sha256'] and digest(LIB/r['normalized'])==d['input_hash']
            q=d['qa'];n=d['native_steps']
            with np.load(path) as a:
                assert np.array_equal(a['x'],x) and np.isfinite(x).all() and np.all(x[-61:]==x[-1])
                assert not q['warnings'] and q['false_air']==0 and q['velocity_fraction']<=1.00001
                assert a['id_ok'].mean()>=.8 and a['id_ok'][:n-1].mean()>=.8 and a['collision_mm'].max()<=1
                s=a['sole'];slip=np.linalg.norm(np.diff(s[...,:2],axis=0),axis=-1)*30
                mask=(s[:-1,...,2]<.01)&(s[1:,...,2]<.01)
                assert slip[mask].mean()<=.10 and slip[:n][mask[:n]].mean()<=.10
            _,test=sub.job((k,dict(run='C1',path=str(path),ref_hash=d['ref_hash'])))
            assert not test['above_1mm']
            items[k]=dict(**d,features=features(path,n),path=str(path),split='C1',tag=HISTORY.get(k,d['category']),samples=test['samples'])
    save(W/'old.json',items)
    print('C1',len(items),sum(d['samples'] for d in items.values()))
if __name__=='__main__':audit()
