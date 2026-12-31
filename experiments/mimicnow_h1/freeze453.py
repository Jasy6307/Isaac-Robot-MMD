"""One-time migration. Runtime reads only C1 and the shared H1 source/rig."""
from bank44 import ROOT,HERE,digest,read,save
from pathlib import Path
import shutil,zipfile,hashlib,sys
import numpy as np
from movie444 import archives
import eval443
D=ROOT/'U452'
C=ROOT/'C1'
R=ROOT/'U453'
OLD=read(D/'report.json')['models']
def copy(p,q,h):
    assert digest(p)==h and not q.exists()
    q.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(p,q)
    assert digest(q)==h

def freeze():
    C.mkdir()
    R.mkdir()
    f=ROOT/'U451/policy1920.pt'
    assert read(f.parent/'result.json')['checks']['1920']['sha256']==OLD['C450']['hash']
    copy(f,C/'policy1920.pt',OLD['C450']['hash'])
    bank=ROOT/'U450/c_bank'
    for k,h in dict(read(bank/'seal.json'),**{'seal.json':read(D/'protocol.json')['bank']}).items():
        copy(bank/k,C/'train'/k,h)
    refs,grid=eval443.historical()
    save(C/'grid.json',list(refs))
    np.save(C/'origins.npy',grid)
    meta=read(C/'train/meta.json')
    plan={}; expected={}
    for tag in ['C450','novel_C450']:
        _,items,s,_,_=archives(D/('eval_'+tag))
        assert s['model']==digest(f)
        for k,v in items.items():
            assert k not in plan
            if k in meta:assert meta[k]['hash']==v['ref_hash']
            file='references/'+k+'.npz'
            copy(Path(v['path']),C/file,v['ref_hash'])
            plan[k]=dict(v,path=file)
            expected[k]={p:s['items'][k][p] for p in ('slot','outcomes','durations','planned')}
    assert len(plan)==len(set(v['ref_hash'] for v in plan.values()))==456
    assert list(meta)==[k for k,v in plan.items() if v['group'] in ('retained','train')]
    save(C/'plan.json',plan)
    save(C/'expected.json',expected)
    files={p.relative_to(C).as_posix():digest(p) for p in sorted(C.rglob('*')) if p.is_file()}
    save(C/'manifest.json',dict(baseline='C1',source='C450',seed=450,step=1920,network='L',files=files,
        physics_hz=120,control_hz=30,hold_steps=60,width=109,repetitions=16,controller='U444.actor.command',threshold=8))
    print(digest(C/'manifest.json'))

def archive():
    assert read(R/'acceptance.json')['verified']
    out=ROOT/'archive/U453_AB'
    out.mkdir(parents=True)
    index={}
    for t in ['A','B']:
        ck=Path(OLD[t]['path'])
        assert digest(ck)==OLD[t]['hash']
        sources=[ck,*ck.parent.glob('*.json'),*ck.parent.glob('*.jsonl')]
        for prefix in ('','novel_'):
            path=D/('eval_'+prefix+t)
            assert archives(path)[2]['model']==digest(ck)
            sources.extend([path/(k+'.json') for k in ('audit','summary','plan')])
        sources.extend([D/'report.json',ROOT/'U450/time.json',ROOT/'U445/locked.json'])
        sources.extend(p for p in HERE.glob('*.md') if 'u445' in p.name or 'u450' in p.name or 'u452' in p.name)
        sources.extend(HERE/k for k in ['train445.py','warmup445.py','eval445.py','train450.py','eval450.py','eval452.py'])
        for rel in ['U445/report.json','U450/report.json','U452/protocol.json']:
            sources.append(ROOT/rel)
        src={p.relative_to(HERE.parents[1]).as_posix():p for p in sources}
        spec={n:digest(p) for n,p in src.items()}
        z=out/(t+'.zip')
        with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as a:
            for n,p in src.items():a.write(p,n)
        with zipfile.ZipFile(z) as a:
            assert not a.testzip() and set(a.namelist())==set(spec)
            for n,h in spec.items():
                with a.open(n) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
        index[t]=dict(status='archived',original=str(ck),checkpoint=digest(ck),archive=z.name,sha256=digest(z),files=spec)
    save(out/'index.json',index)
    print({k:len(v['files']) for k,v in index.items()})
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    {'freeze':freeze,'archive':archive}[sys.argv[1]]()
