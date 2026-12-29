"""Build a local, QA-tagged 30-clip Anon reference library before U3 inference."""
from pathlib import Path
import json,sys,os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,m):p.write_text(json.dumps(m,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def build(item):
    import torch
    torch.set_num_threads(1)
    from src.u4_ik import fit,select
    from src.u4_check import audit
    from src.motion_library import digest
    folder,k,m,out=item
    src=folder/(k+'.npz')
    z=np.load(src)
    p,h=z['p'],z['heights']
    assert p.shape==(len(p),18,3) and h.shape==(len(p),2)
    i,count=select(p,h)
    arr,qa=fit(p[i:i+count+1],h[i:i+count+1])
    audit(arr,qa)
    path=out/(k+'.npz')
    np.savez(path,**arr)
    meta=dict(name=m['name'],source=m['source'],url=m['url'],start=i,steps=count,qa=qa,
        original=m,input_hash=digest(src),ref_hash=digest(path))
    write(out/(k+'.json'),meta)
    print(k,qa['warnings'],round(qa['max_depth_mm'],1),round(qa['id_feasible'],2),flush=True)
    return meta

def run():
    os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
    out=root/sys.argv[1]
    assert sys.argv[1].isidentifier()
    out.mkdir(exist_ok=False)
    inputs=[]
    for name in ['CMU','STYLE']:
        folder=root/'U4source'/name
        for k,m in sorted(read(folder/'manifest.json').items()):
            inputs.append((folder,k,m,out))
    assert len(inputs)==len({m['sha256'] for _,k,m,_ in inputs})==30
    with ProcessPoolExecutor(max_workers=5) as pool:
        bank={item[1]:rec for item,rec in zip(inputs,pool.map(build,inputs))}
    from src.motion_library import digest,SCHEMA,RIG,ASSET,LAYOUT,MotionLibrary
    write(out/'manifest.json',bank)
    lib=out/'library'
    lib.mkdir()
    xs,cs,items=[],[],[]
    for key,m in bank.items():
        data=np.load(out/(key+'.npz'))
        items.append(dict(id=key,name=m['name'],frames=m['steps']+61,active_steps=m['steps'],offset=sum(map(len,xs)),usage='evaluation only',qa=m['qa']))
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
    print('READY',digest(out/'manifest.json'))
if __name__=='__main__':run()
