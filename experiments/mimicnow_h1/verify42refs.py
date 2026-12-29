"""Read-only recheck of all 42 U4.2 development references against their source files."""
from repair42 import (dest, sources, order, triangulate, pose, validate, audit, read,
    MotionLibrary, norm, links, digest, np, ProcessPoolExecutor)


def check(key):
    parent=sources[0 if key[0] in 'CS' else 1]
    m=read(dest/(key+'.json'))
    old=read(parent/(key+'.json'))
    assert m==read(dest/'manifest.json')[key]
    assert old==read(parent/'manifest.json')[key]
    for k in old:
        if k not in ('qa','ref_hash'):assert m[k]==old[k]
    record=read(dest/'comparison.json')[key]
    assert record['before']==old['qa'] and record['after']==m['qa']
    assert record['modified']==(key in ['D01','D05','D06'])
    if not record['modified']:
        for ext in ('.json','.npz'):
            assert digest(dest/(key+ext))==digest(parent/(key+ext))
    assert digest(dest/(key+'.npz'))==m['ref_hash']
    assert digest(parent/(key+'.npz'))==old['ref_hash']
    arr=dict(np.load(dest/(key+'.npz')))
    prev=np.load(parent/(key+'.npz'))
    for name in ('heights','adjusted_heights','names'):
        assert np.array_equal(arr[name],prev[name])
    x=arr['x']
    n=m['steps']+1
    assert len(x)==n+60 and np.array_equal(x[:,3:12],prev['x'][:,3:12])
    s,c=MotionLibrary(dest/'library').get(key)
    assert np.array_equal(s,x) and np.array_equal(c,arr['contact'])
    contact,qa=validate(x)
    assert np.array_equal(c,contact)
    p0,arm,h=triangulate(dict(m,key=key))
    assert np.allclose(h,arr['heights'])
    P,_=pose(x)
    assert np.allclose(P,arr['bones'])
    wrist=P[:n,links('wrist_deviation')]-P[:n,links('shoulder_yaw')]
    qa.update(wrist_rms_cm=float(np.sqrt(np.mean(norm(wrist-arm)**2))*100),
        root_shift_cm=float(norm(x[:n,:3]-p0).max()*100),speed_ratio=qa['velocity_fraction'])
    fresh={'x':x,'heights':h}
    audit(fresh,qa)
    for name in ('id_ok','sole','com','collision_mm'):
        assert np.array_equal(arr[name],fresh[name]),(key,name)
    for k,v in qa.items():
        if k in ('pairs','warnings'):assert v==m['qa'][k],(key,k)
        else:assert np.allclose(v,m['qa'][k],atol=1e-6,rtol=1e-6),(key,k,v,m['qa'][k])
    assert not qa['warnings']
    if key=='D01':
        z=arr['sole'][...,2].min(-1)
        ctr=arr['sole'][:,1,:,:2].mean(1)
        print('D01 lift >2.5cm (source, FK)',(h[:,0]>.025).sum(),(z[:,0]>.025).sum(),
            'peak m',h[:,0].max(),z[:,0].max(),'stance max drift m',norm(ctr-ctr[:1]).max(),
            'right contact frames',contact[:n,1].sum(),'of',n)
    return qa


if __name__=='__main__':
    cfg=read(dest/'library/library.json')
    bank=read(dest/'manifest.json')
    assert list(bank)==order==[k['id'] for k in cfg['clips']]
    assert cfg['hz']==30 and cfg['physics_hz']==120 and cfg['hold_steps']==60
    for c in cfg['clips']:
        m=bank[c['id']]
        assert c['usage']=='development and training' and m['qa']==c['qa']
        assert c['active_steps']==m['steps']==c['frames']-61
    with ProcessPoolExecutor(max_workers=4) as exe:
        qa=list(exe.map(check,order))
    print('count',len(qa),'ID frames',sum(q['id_frames'] for q in qa),
        'passed',sum(round(q['id_feasible']*q['id_frames']) for q in qa))
    for k in ['id_feasible','wrist_rms_cm','root_shift_cm','sole_rms_cm','slip_mps','max_depth_mm','airborne','collision_frames']:
        v=[q[k] for q in qa]
        print(k,min(v),float(np.mean(v)),max(v))
    for name in ('manifest.json','comparison.json','library/library.json','library/states.npy','library/contacts.npy'):
        print(name,digest(dest/name))
