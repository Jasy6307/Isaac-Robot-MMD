"""Release only reference-QA decisions. Never consult closed-loop scores.
The 109 historical test records remain intact. H03 is diagnostic only.
"""
from prep443 import U,HERE,ROOT,LIB,read,digest,save,Path,sys,np,csv
from collections import Counter
import shutil
L=U/'library'
SPEED=np.array([j['velocity'] for j in read(HERE/'configs/anon_v4.json')['joints']])
def inspect(k,d,run):
    path=U/run/(k+'.npz')
    if not path.with_suffix('.json').exists():return
    m=read(path.with_suffix('.json'))
    q=m['qa']
    assert digest(path)==m['ref_hash'] and d['row']['SHA256']==m['source']
    with np.load(path,allow_pickle=False) as a:
        x=a['x'];s=a['sole'];dyn=a['id_ok'];depth=a['collision_mm'];t=d['steps']
        assert len(x)==m['steps']+61 and x.shape[1]==80 and np.isfinite(x).all()
        assert len(s)==len(x)-60 and np.array_equal(x[-61:],np.tile(x[-1],(61,1)))
        assert t+q['tail_steps']==m['steps']
        assert abs(q['native_id']-dyn[:t-1].mean())<1e-9
        assert abs(q['id_feasible']-dyn.mean())<1e-9 and abs(depth.max()-q['max_depth_mm'])<1e-7
        slip=np.linalg.norm(np.diff(s[:t+1,:,:,:2],axis=0),axis=-1)*30.
        mask=(s[:t,:,:,2]<.01)&(s[1:t+1,:,:,2]<.01)
        q['native_slip_mps']=float(slip[mask].mean())
        q['end_foot_cm']=float(s[-1,:,:,2].min(1).max()*100)
        q['invalid_twist']=int((~a['twist_valid']).sum())
        q['invalid_tilt']=int((~a['tilt_valid']).sum())
        q['step_speed_ratio']=float((np.abs(np.diff(x[:,18:49],axis=0))*30/SPEED).max())
        q['tail_id']=float(dyn[t-1:].mean()) if q['tail_steps'] else None
        if q['native_slip_mps']>.10 and '滑移' not in q['warnings']:q['warnings'].append('原段滑移')
        if not q['warnings']:
            assert q['native_id']>=.8 and dyn.mean()>=.8 and depth.max()<=1 and q['slip_mps']<=.10
            assert q['sole_rms_cm']<=2 and q['native_rms_cm']<=2 and q['root_shift_cm']<=10 and q['wrist_rms_cm']<=8
            assert q['end_mps']<=.55 and q['false_air']==0 and q['velocity_fraction']<=1.00001
    return dict(run=run,path=str(path),**m)
def choose(k,d):
    versions=[m for run in ['r0','r3','r4','r5','r6','r7','r8','r9'] if (m:=inspect(k,d,run))]
    # Preserve a native motion if it satisfies QA. Prefer settled tails on the five historical cut-offs.
    if k in ['E05','A17','H01','H08'] or any(m['qa']['tail_steps'] for m in versions):
        versions.sort(key=lambda m:(m['qa']['end_mps']>.05, -m['qa']['id_feasible']))
    good=[m for m in versions if not m['qa']['warnings']]
    if k=='H03':return next(m for m in versions if m['run']=='r3')
    preferred=['r9','r8']+(['r3'] if k=='B01' else [])
    for run in preferred:
        for m in good:
            if m['run']==run:return m
    if good:return good[0]
def oldref(k,d):
    p=Path(d['old']);m=read(p.parent/'manifest.json')[k]
    assert m['ref_hash']==d['old_hash']==digest(p)
    return dict(path=str(p),ref_hash=d['old_hash'],qa=m['qa'])
def seed(k):
    p=U/'seed'/(k+'.npz');m=read(p.with_suffix('.json'))
    assert digest(p)==m['ref_hash']
    return dict(path=str(p),**m)
def select(data):
    ok={k:m for k,d in data.items() if (m:=choose(k,d))}
    out={k:k for k,d in data.items() if 'old'in d and k in ok}
    substitutes={};missing=[k for k,d in data.items() if 'old'in d and k not in ok]
    reserve=[k for k,d in data.items() if k.startswith('X') and k in ok and k!='X052']
    # Keep the same class and fold. X052 was close to E06 across folds.
    for k,d in data.items():
        if 'old'in d or not k.startswith('N'):continue
        if k in ok and k!='N180':out[k]=k;continue
        avail=[s for s in reserve if (data[s]['category'],data[s]['group'])==(d['category'],d['group'])]
        if avail:
            s=avail[0];out[k]=s;reserve.remove(s);substitutes[k]=s
        elif k in ok:out[k]=k
        else:missing.append(k)
    print('coverage',len(out),'missing',missing,'replacements',substitutes,flush=True)
    print('not cleared',[k for k in data if k not in ok],flush=True)
    return out,ok,missing,substitutes
def main():
    data=read(U/'sources.json')
    order,ok,missing,rep=select(data)
    if '--freeze' not in sys.argv:return
    assert not missing and len(order)==409 and len(set(order.values()))==409
    assert len(list((U/'r0').glob('*.json')))==len(data)
    assert not L.exists() and not (U/'eval_plan.json').exists()
    cross=read(U/'subframes/summary.json')
    assert cross['count']==409 and not cross['bad']
    assert all(cross['results'][k]['ref_hash']==ok[k]['ref_hash'] for k in order.values())
    plan={};lib={};split={k:[] for k in ('retained','historical','train','validation','blind','diagnostic')}
    library_rows=[]
    def job(prefix,k,d,m,g):
        plan[prefix+'_'+k]=dict(path=m['path'],name=d['name'],group=g,ref_hash=m['ref_hash'])
    for original,k in order.items():
        d=data[k];m=ok[k];g=d['group'];r=d['row'];q=m['qa']
        legacy='old' in d
        prior=oldref(k,d) if legacy else seed(k)
        job('old' if legacy else 'raw',k,d,prior,('old_' if legacy else 'raw_')+g)
        if k=='H03':g='diagnostic'
        assert not q['warnings'] or g=='diagnostic'
        assert q['step_speed_ratio']<=1.00001
        assert g=='diagnostic' or q['tail_id'] is None or q['tail_id']>=.8
        split[g].append(k)
        doc=dict(name=d['name'],source=r['编号'],group=g,category=d.get('category','历史'),planned_id=original,
                 original=dict(dataset=r['动作库'],sha256=r['SHA256'],source=r['编号'],raw_fps=int(r['源帧频']),
                               description=r['描述'],normalized=r['归一化相对路径'],bvh=r['BVH相对路径']),
                 start=d['start'],first=d['first'],last=d['last'],native_steps=d['steps'],steps=m['steps'],
                 corrected=d['corrected'],input_hash=d['input_hash'],ref_hash=m['ref_hash'],qa=q,
                 previous_qa=prior['qa'],previous_hash=prior['ref_hash'],method=m['run'],pilot=d['pilot'])
        lib[k]=doc
        job('fix' if legacy else 'new',k,d,dict(m,path=str(L/(k+'.npz'))),g)
        library_rows.append(dict(id=k,planned=original,role=g,source=r['编号'],dataset=r['动作库'],category=doc['category'],
            pilot=d['pilot'],fps=doc['original']['raw_fps'],first=d['first'],last=d['last'],steps=d['steps'],tail=q['tail_steps'],
            version=m['run'],old_warning='|'.join(prior['qa']['warnings']),new_warning='|'.join(q['warnings']),
            **{v:q[v] for v in ['slip_mps','near_p95_mps','sole_rms_cm','id_feasible','native_id','max_depth_mm','wrist_rms_cm','root_shift_cm','planned_flight','end_mps','tilt_deg','twist_deg']}))
    assert [len(x) for x in split.values()]==[87,21,240,30,30,1]
    assert all(k in order and order[k]==k for k,d in data.items() if d['pilot'])
    assert len({v['original']['sha256'] for v in lib.values()})==409
    for g in ['train','validation','blind']:
        fs={data[k]['family'] for k in split[g]}
        assert all(not fs.intersection(data[k]['family'] for k in split[b]) for b in ['train','validation','blind'] if b!=g)
    L.mkdir()
    for k,m in lib.items():
        p=L/(k+'.npz');shutil.copyfile(ok[k]['path'],p)
        assert digest(p)==m['ref_hash']
    save(L/'manifest.json',lib);save(L/'split.json',split)
    save(L/'training_ids.json',split['retained']+split['train'])
    save(L/'selection.json',dict(replacements=rep,remaining=[k for k in data if k not in lib],order=order))
    with (L/'quality.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(library_rows[0]));w.writeheader();w.writerows(library_rows)
    save(U/'eval_plan.json',plan)
    paths=[U/f for f in ['sources.json','duplicates.json','eval_plan.json','subframes/summary.json','flight.json']]+[L/f for f in ['manifest.json','split.json','training_ids.json','quality.csv','selection.json']]
    save(L/'seal.json',dict(schema='u443.1',inputs={str(p.relative_to(U)):digest(p) for p in paths},
            scripts={f:digest(HERE/f) for f in ('prep443.py','retarget443.py','orient443.py','refine443.py','stop443.py','release443.py','sweep443.py','fixA17443.py','duplicate443.py','subframe443.py','project43.py','ground43.py','src/u4_check.py','src/u4_ik.py')},
            controls=30,physics=120,hold=60,open_issues=['H03 diagnostic only'],frozen_model=digest(ROOT/'U442b/full/CL/policy0036.pt')))
    print('SEALED',len(lib),len(plan),{k:len(v) for k,v in split.items()})
if __name__=='__main__':main()
