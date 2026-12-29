"""Build three disjoint input sets. No policy or performance data is used."""
from ground43 import (np,norm,validate,source,paths,root,digest,read,write,shutil,ProcessPoolExecutor,
                      audit,WARNED,SCHEMA,LAYOUT,ASSET,RIG,MotionLibrary,pose,links)
from pathlib import Path
import sys

def check_one(t):
    folder,key=t
    m=read(folder/(key+'.json'))
    ref=folder/(key+'.npz')
    assert digest(ref)==m['ref_hash']
    with np.load(ref) as a:
        d=dict(a)
    x=d['x']
    assert m['steps']+61==len(x)
    c,q=validate(x)
    assert np.array_equal(c,d['contact']) and q['sole_min_m']>-.00001
    q.update(root_shift_cm=m['qa']['root_shift_cm'],wrist_rms_cm=m['qa']['wrist_rms_cm'])
    regen=m.get('method')=='ground43'
    if regen:
        old,_,(p0,arm,h),before=source(key)
        assert m['steps']==old['steps'] and m['start']==old['start'] and m['input_hash']==old['input_hash']
        assert np.array_equal(h,d['original_heights']) and np.array_equal(before['adjusted_heights'],d['legacy_adjusted'])
        P=pose(x)[0]
        assert np.allclose(d['bones'],P)
        wrist=P[:-60,links('wrist_deviation')]-P[:-60,links('shoulder_yaw')]
        q.update(wrist_rms_cm=float(np.sqrt(np.mean(norm(wrist-arm)**2))*100),
                 root_shift_cm=float(norm(x[:-60,:3]-p0).max()*100))
    else:
        assert digest(paths(key)[1]/ref.name)==m['ref_hash']
        assert digest(paths(key)[0]/ref.name)==m['input_hash']
    audit(d,q)
    for field in ['id_feasible','sole_rms_cm','slip_mps','root_shift_cm','wrist_rms_cm','max_depth_mm','airborne','pair_count']:
        assert np.isclose(q[field],m['qa'][field],atol=2e-5),(key,field,q[field],m['qa'][field])
    assert q['warnings']==m['qa']['warnings']
    if regen:
        close=(d['sole'][...,2].min((1,2))<=.00001)
        assert (close | d['flight']).all()
        q.update(raw_sole_rms_cm=float(np.sqrt(np.mean((d['sole'][...,2].min(-1)-h)**2))*100),
                 intentional_flight=int(d['flight'].sum()),unplanned_air=int((~close & ~d['flight']).sum()))
        assert np.isclose(q['raw_sole_rms_cm'],m['qa']['raw_sole_rms_cm'])
    v=np.diff(x[:-60,:2],axis=0)*30
    yaw=np.unwrap(np.arctan2(x[:-60,6],x[:-60,3]))
    forward=(v*x[:-61,[3,6]]).sum(1)
    sp=norm(v)
    q.update(top_speed=float(sp.max()),back_speed=float(forward.min()),yaw_span=float(np.rad2deg(np.ptp(yaw))),
             brake_0p5=float(max(sp[:-15]-sp[15:])),last_speed=float(sp[-1]),hash=m['ref_hash'])
    return q

def build(group):
    out=root/('U43'+group)
    if group=='dev':
        base={**read(root/'U42smooth/manifest.json'),**read(root/'U42blind/manifest.json')}
        assert len(base)==54 and set(k for k,r in base.items() if r['qa']['warnings'])==set(WARNED)
        folders={k:root/'U43fix16' if k in WARNED else paths(k)[1] for k in base}
        rejected={}
        usage='development'
    else:
        src=root/('U43x16' if group=='extra' else 'U43held16')
        records=read(src/'manifest.json')
        assert len(records)==(32 if group=='extra' else 16)
        rejected={k:m['qa']['warnings'] for k,m in records.items() if group=='extra' and m['qa']['warnings']}
        folders={k:src for k in records if k not in rejected}
        usage='training' if group=='extra' else 'blind, evaluation only'
    with ProcessPoolExecutor(max_workers=5) as pool:
        checks=dict(zip(folders,pool.map(check_one,[(f,k) for k,f in folders.items()])))
    if group!='blind':
        assert not any(q['warnings'] for q in checks.values())
    if group=='dev':assert sum('unplanned_air' in q for q in checks.values())==9
    out.mkdir(exist_ok=False)
    bank={}
    for k,f in folders.items():
        m=read(f/(k+'.json'))
        if k=='E05':
            m['name']='滑板停启（平地改编）'
        shutil.copyfile(f/(k+'.npz'),out/(k+'.npz'))
        assert digest(out/(k+'.npz'))==m['ref_hash']
        if k not in WARNED and group=='dev':
            shutil.copyfile(f/(k+'.json'),out/(k+'.json'))
            assert m==base[k]
        else:write(out/(k+'.json'),m)
        bank[k]=m
    write(out/'checks.json',checks)
    write(out/'manifest.json',bank)
    lib=out/'library'
    lib.mkdir()
    xs,cs,items=[],[],[]
    for key,m in bank.items():
        data=np.load(out/(key+'.npz'))
        items.append(dict(id=key,name=m['name'],frames=m['steps']+61,active_steps=m['steps'],offset=sum(map(len,xs)),usage=usage,qa=m['qa']))
        xs.append(data['x'])
        cs.append(data['contact'])
    for name,arr in [('states',xs),('contacts',cs)]:np.save(lib/(name+'.npy'),np.concatenate(arr))
    write(lib/'library.json',dict(schema=SCHEMA,hz=30,physics_hz=120,hold_steps=60,layout=LAYOUT['reference'],
       asset_sha256=digest(ASSET),rig_sha256=digest(RIG),clips=items,files={n:digest(lib/n) for n in ('states.npy','contacts.npy')},
       attribution='CMU Graphics Lab mocap.cs.cmu.edu NSF EIA-0196217 · 100STYLE Ian Mason CC BY 4.0 https://www.ianxmason.com/100style/ · resampled, cropped and retargeted'))
    db=MotionLibrary(lib)
    for k,x,c in zip(bank,xs,cs):
        a,b=db.get(k)
        assert np.array_equal(a,x) and np.array_equal(b,c)

    seal=dict(plan=digest(root/'U43split/plan.json'),manifest=digest(out/'manifest.json'),
              library=digest(lib/'library.json'),checks=digest(out/'checks.json'),usage=usage,
              rejected=rejected,keys=list(bank),inputs={f:digest(Path(__file__).parent/f) for f in
              ['ground43.py','init43.py','project43.py','wrench43.py','pack43.py','source43.py','src/u4_check.py']})
    write(out/'seal.json',seal)
    print(out,len(bank),'warnings',sum(bool(q['warnings']) for q in checks.values()),'excluded',rejected,'seal',digest(out/'seal.json'))

if __name__=='__main__':
    for which in sys.argv[1:]:
        assert which in ('dev','extra','blind')
        build(which)
