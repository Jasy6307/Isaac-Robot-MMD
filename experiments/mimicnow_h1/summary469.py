"""Aggregate probe and reference diagnostics, preserving training vs held-out partitions."""
from diagnose469 import U,BASE,read,save,np,Path,com,features,digest
from collections import Counter
def mean(x):return float(np.mean(x)) if len(x) else None
def summarize():
    d=read(U/'diagnosis.json')
    rows=d['rows']
    motion={v['id']:v for v in rows}
    p=read(BASE/'selected/eval/plan.json')
    official=read(BASE/'selected/eval/summary.json')
    check=read(U/'probe/setup.json')
    assert check['model']==official['model']
    groups={}
    for v in rows:
        if v['category']=='其他':continue
        groups.setdefault(v['split']+v['category'],[]).append(v['id'])
    assert sum(map(len,groups.values()))==256
    probes={}
    for mode in ('base','effort','speed','both','servo','wide','narrow','repeat'):
        a=read(U/'probe'/(mode+'.json'))
        if mode=='base':base=a
        assert list(a)==check['keys']
        probes[mode]={}
        for g,keys in groups.items():
            probes[mode][g]=dict(n=len(keys),passed=sum(a[k]['pass_rate']>=.5 for k in keys),
              replica=mean([a[k]['pass_rate'] for k in keys]),progress=mean([a[k]['steps']/a[k]['planned'] for k in keys]),
              lost=[k for k in keys if a[k]['pass_rate']<.5<=base[k]['pass_rate']],
              gained=[k for k in keys if base[k]['pass_rate']<.5<=a[k]['pass_rate']])
    assert all(base[k]['outcomes']==a[k]['outcomes'] for k in a)
    launch={}
    for mode in ('base','sham','half','full','reference_flight','reference_landing','repeat'):
        a=read(U/'launch'/(mode+'.json'))
        assert len(a)==10
        launch[mode]=dict(pass_count=sum(sum(v['outcomes']) for v in a.values()),completed=sum(round(v['completed']*16) for v in a.values()),
            passed=[k for k,v in a.items() if v['pass_rate']>=.5],mean_steps=mean([v['steps'] for v in a.values()]))
    high={};single=[];limits=Counter()
    for k,v in motion.items():
        if v['category'] not in ('跳跃与落地','单脚支撑'):continue
        with np.load(p[k]['path']) as src:x=src['x']
        with np.load(BASE/'selected/eval'/(k+'.npz')) as f:
            force=f['force'];actual=f['x'];cmd=f['cmd']
        if v['peak_cm']>10:
            i=v['takeoff'];j=v['landing']
            c=com(x)
            t=np.arange(j-i)/30.
            A=np.column_stack((np.ones(len(t)),t))
            z=c[i:j].copy();z[:,2]+=4.905*t*t
            delta=z-A@np.linalg.lstsq(A,z,rcond=None)[0]
            from diagnose469 import lo,hi,joints,leg
            clip=(cmd[i-9:i]<lo-1e-5)|(cmd[i-9:i]>hi+1e-5)
            for idx in leg:limits[joints[idx]['child']]+=int(clip[:,idx].sum())
            high[k]=dict(z_error_mm=float(abs(delta[:,2]).max()*1000),xy_error_mm=float(np.linalg.norm(delta[:,:2],axis=1).max()*1000),
                ref_speed=v['ref_vz'],actual_speed=v['vz1'],ratio=v['vz1']/v['ref_vz'],peak_error_cm=v['com_error_cm'],
                ref_peak_cm=v['peak_cm'],force_before_n=mean(force[i-9:i].sum(1)),unloaded=v['unloaded_frames'],
                speed_gap_xy=float(np.linalg.norm((com(actual)[i+1,:2]-com(actual)[i-1,:2]-c[i+1,:2]+c[i-1,:2])*15)))
        if v['category']!='单脚支撑':continue
        z=features(x)[:v['frames'],350:372:3].reshape(-1,2,4).min(2)
        support=z<.025
        active=(support.sum(1)==1)&(z.max(1)>.05)
        idx=np.flatnonzero(active)
        idx=idx[(idx>0)&(idx<=len(force))]
        good=support[idx]
        match=force[idx-1]>30
        late=idx[idx>len(force)-12]
        single.append(dict(id=k,split=v['split'],passed=v['u468']>=8,frames=len(idx),planned=int(active[1:].sum()),
             support_lost=int((good&~match).sum()),swing_contact=int((~good&match).sum()),
             mismatch=int((match!=good).any(1).sum()),late_frames=len(late),
             late_mismatch=int(((force[late-1]>30)!=support[late]).any(1).sum()),
             term='termination' in v['reason']))
    for zone in ('train','held'):
        for ok in (True,False):
            s=[v for v in single if v['split']==zone and v['passed']==ok]
            print(zone,ok,len(s),{key:sum(v[key] for v in s) for key in list(s[0])[3:]})
    print('high',len(high),[(k,round(v['z_error_mm'],1),round(v['xy_error_mm'],1),v['unloaded']) for k,v in high.items()])
    print('means',{k:round(mean([v[k] for v in high.values()]),3) for k in high[next(iter(high))]})
    print(limits,launch)
    save(U/'summary.json',dict(probes=probes,launch=launch,high=high,angle_clips=dict(limits),single=single,
         script={f:digest(Path(__file__).with_name(f+'.py')) for f in ['diagnose469','probe469','launch469','summary469']}))
if __name__=='__main__':summarize()
