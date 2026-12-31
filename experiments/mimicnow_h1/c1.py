"""MimicNow-H1 stable baseline. Defaults never select a checkpoint by timestamp."""
import os,sys,traceback,argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from bank44 import ROOT,HERE,read,save,digest
REGISTRY=read(HERE/'baseline.json')
BASE=ROOT/REGISTRY['active']
CHECKPOINT=ROOT/REGISTRY['checkpoint']
SEAL=REGISTRY['manifest_sha256']
assert BASE==ROOT/'C1' and CHECKPOINT==BASE/'policy1920.pt'
if not __debug__:raise RuntimeError('Integrity checks require Python without -O')

def manifest():
    assert digest(BASE/'manifest.json')==SEAL,'Changed C1 manifest'
    return read(BASE/'manifest.json')

def verify(train_only=False):
    m=manifest()
    for f,h in REGISTRY['runtime'].items():
        assert digest(HERE/f)==h,'Changed C1 runtime: '+f
    for f,h in m['files'].items():
        if not train_only or f.startswith('train/'):
            assert digest(BASE/f)==h,f
    return m

def state():
    import torch
    from src.u444 import NOBS
    assert digest(CHECKPOINT)==manifest()['files'][CHECKPOINT.name]
    x=torch.load(CHECKPOINT,weights_only=True,map_location='cpu')
    assert (x['schema'],x['size'],x['seed'],x['step'],x['parent'],x['nobs'])==('u450.1','C',450,1920,None,NOBS)
    return x

def actor(device='cpu'):
    from src.u444 import Policy
    net=Policy()
    net.load_state_dict(state()['model'],strict=True)
    return net.to(device).eval()

def dataset():
    from bank44 import features
    verify(True)
    meta=read(BASE/'train/meta.json')
    with np.load(BASE/'train/references.npz',allow_pickle=False) as f:
        x,lengths=f['x'],f['lengths']
    assert x.shape==(sum(lengths),80) and np.isfinite(x).all()
    assert len(meta)==len(lengths)==len({v['hash'] for v in meta.values()})==327
    assert all(v['group'] in ('retained','train') and v['native_steps']+61<=n for v,n in zip(meta.values(),lengths))
    return meta,[features(block) for block in np.split(x,lengths.cumsum()[:-1])]

def grid():
    return read(BASE/'grid.json'),np.load(BASE/'origins.npy',allow_pickle=False)

def selection(split):
    return {k:dict(v,path=str(BASE/v['path'])) for k,v in read(BASE/'plan.json').items()
            if (v['group']=='novel')==(split=='novel')}

def protocol():
    m=verify()
    return dict(tag='C1',checkpoint=str(CHECKPOINT),model=m['files'][CHECKPOINT.name],seal=SEAL,
        **{k:m[k] for k in ('physics_hz','control_hz','hold_steps','width','repetitions','controller')})

def execute(out,plan):
    import eval443,eval444
    from src import u444
    refs,origins=grid()
    pages=eval443.pages(plan,refs)
    with patch.object(eval443,'historical',grid),patch.object(eval443,'CHECKPOINT',CHECKPOINT),patch.object(eval444,'frozen',protocol),patch.object(u444,'U444',lambda f,d:SimpleNamespace(actor=actor(d))):
        eval444.execute(protocol(),out,plan,pages,origins)

def evaluate(folder,split):
    import eval443
    protocol()
    out=folder/split
    out.mkdir(parents=True)
    (out/'pid.txt').write_text(str(os.getpid()))
    save(out/'plan.json',selection(split))
    plan=eval443.load_plan(out/'plan.json',grid()[0])
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        execute(out,plan)
        rc=0
    except Exception:traceback.print_exc()
    finally:app.close(exit_code=rc)
    raise SystemExit(rc)

def check():
    import torch
    torch.set_num_threads(2)
    meta,data=dataset()
    refs=read(BASE/'plan.json')
    assert len(refs)==456 and len(meta)==327
    with np.load(BASE/'train/references.npz') as bank:
        for k,x in zip(meta,np.split(bank['x'],bank['lengths'].cumsum()[:-1]),strict=True):
            with np.load(BASE/refs[k]['path']) as z:assert np.array_equal(x,z['x']),k
    for split in ('prior','novel'):execute(None,selection(split))
    print('C1 verified: 327 train / 456 regression')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','eval','audit','movie','train','continue','dashboard'])
    p.add_argument('--out',type=Path)
    p.add_argument('--split',choices=['prior','novel'],default='prior')
    p.add_argument('--rounds',type=int)
    p.add_argument('--clips',nargs='+')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.action=='check':return check()
    if not a.out:p.error('--out is required')
    folder=a.out.resolve()
    if folder==BASE or BASE in folder.parents:p.error('C1 is immutable')
    if a.action=='eval':return evaluate(folder,a.split)
    if a.action=='audit':
        from c1_audit import audit
        audit(folder)
        from c1_review import publish
        return publish(folder)
    if a.action=='movie':
        from c1_movie import record
        return record(folder,a.split,a.check_only,a.clips)
    if a.action=='dashboard':
        if not (folder/'dashboard.html').is_file():p.error('Dashboard missing')
        print((folder/'dashboard.html').as_uri())
        return
    from c1_train import launch
    launch(folder,a.action,a.rounds,a.check_only)
if __name__=='__main__':main()
