"""Build and seal the 12 previously unseen references. No model invocation."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,concurrent.futures as cf
import numpy as np
from blind42_source import ROOT,SRC,isolate,read,write,hashfile
from u4_prepare import build
OUT=ROOT/'U42blind'

def main():
    isolate()
    items=[]
    excluded={hashfile(p) for directory in ('U4source','U41source') for p in (ROOT/directory).rglob('*.bvh')}
    for name in ('CMU','STYLE'):
        folder=SRC/name
        bank=read(folder/'manifest.json')
        for k,m in sorted(bank.items()):
            path=folder/(m['source']+'.bvh') if name=='CMU' else folder/'raw'/m['source']
            assert hashfile(path)==m['sha256'] and m['sha256'] not in excluded
            assert hashfile(folder/(k+'.npz'))==m.get('normalized_sha256',m.get('file_hash'))
            items.append((folder,k,m,OUT))
    assert len(items)==len(set(m['sha256'] for d,k,m,o in items))==12
    OUT.mkdir(exist_ok=False)
    with cf.ProcessPoolExecutor(max_workers=3) as pool:
        manifest={item[1]:m for item,m in zip(items,pool.map(build,items))}
    write(OUT/'manifest.json',manifest)
    from src.motion_library import MotionLibrary,digest,SCHEMA,LAYOUT,RIG,ASSET
    library=OUT/'library'
    library.mkdir(exist_ok=False)
    clips=[]
    xs=[]
    cs=[]
    for k,m in manifest.items():
        file=OUT/(k+'.npz')
        assert digest(file)==m['ref_hash']
        with np.load(file) as z:
            x,c=z['x'],z['contact']
        assert len(x)==len(c)==m['steps']+61 and np.isfinite(x).all()
        clips.append(dict(id=k,name=m['name'],frames=len(x),active_steps=m['steps'],offset=sum(map(len,xs)),usage='evaluation only',qa=m['qa']))
        xs.append(x)
        cs.append(c)
    for name,series in [('states',xs),('contacts',cs)]:np.save(library/(name+'.npy'),np.concatenate(series))
    write(library/'library.json',dict(schema=SCHEMA,hz=30,physics_hz=120,hold_steps=60,layout=LAYOUT['reference'],
        asset_sha256=digest(ASSET),rig_sha256=digest(RIG),clips=clips,files={n:digest(library/n) for n in ('states.npy','contacts.npy')},
        attribution='CMU Graphics Lab mocap.cs.cmu.edu NSF EIA-0196217 · The 100STYLE Dataset - Ian Mason CC BY 4.0 https://www.ianxmason.com/100style/ · resampled, cropped and retargeted'))
    check=MotionLibrary(library)
    for k,x,c in zip(manifest,xs,cs):
        a,b=check.get(k)
        assert np.array_equal(x,a) and np.array_equal(c,b)
    print('READY',digest(OUT/'manifest.json'))

if __name__=='__main__':main()
