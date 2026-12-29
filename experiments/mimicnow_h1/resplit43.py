"""Exclude an exact mirror duplicate discovered on download. No policy is loaded."""
from source43 import ROOT,read,write,hashfile,shutil,cmu,plan,sys
from pathlib import Path
import time

def run():
    old=ROOT/'U43duplicate'
    tmp=ROOT/'U43testsource'
    logs=ROOT/'U43split'
    original=read(logs/'plan.json')
    assert original['reserved']['CMU'][6][0]=='105_17'
    overlap=hashfile(old/'CMU/105_17.bvh')
    assert overlap==hashfile(ROOT/'U43source/CMU/91_17.bvh')
    original['reserved']['CMU'][6]=['82_12','轻快快走']
    correction=dict(original=hashfile(logs/'plan.json'),slot='H07',removed='105_17',overlap=overlap,
            train='91_17',replacement='82_12',reason='byte-identical BVH detected before fitting',final=original)
    if not (logs/'correction.json').exists():write(logs/'correction.json',correction)
    assert read(logs/'correction.json')==correction
    cmu.out=tmp/'CMU'
    cmu.out.mkdir(exist_ok=True,parents=True)
    cmu.selections=original['reserved']['CMU']
    if not (tmp/'STYLE').exists():shutil.copytree(old/'STYLE',tmp/'STYLE')
    for p in (old/'CMU').iterdir():
        if p.suffix.lower() in ('.txt','.bvh') and p.name!='105_17.bvh' and not (cmu.out/p.name).exists():
            shutil.copyfile(p,cmu.out/p.name)
    for i in range(3):
        try:
            cmu.get('data/082/82_12.bvh')
            break
        except Exception:
            if i==2:raise
            time.sleep(2)
    if not (cmu.out/'H07.npz').exists():
        cmu.main()
        meta=read(cmu.out/'manifest.json')
        for k in meta:(cmu.out/(k+'.npz')).rename(cmu.out/('H'+k[1:]+'.npz'))
        write(cmu.out/'manifest.json',{'H'+k[1:]:v for k,v in meta.items()})
    evidence={}
    for dataset in ('CMU','STYLE'):
        previous=[p for tag in ('U4source','U41source','U42source','U43source') for p in (ROOT/tag/dataset).rglob('*.bvh')]
        held=list((tmp/dataset).rglob('*.bvh'))
        assert len(held)==8
        assert {p.stem for p in held}=={k for k,_ in original['reserved'][dataset]}
        assert {p.stem.split('_')[0] for p in previous}.isdisjoint(p.stem.split('_')[0] for p in held)
        evidence[dataset]={str(p.relative_to(ROOT)):hashfile(p) for p in previous+held}
    all_hashes=[v for bank in evidence.values() for v in bank.values()]
    assert len(set(all_hashes))==len(all_hashes)>=102  # also includes three unused earlier downloads
    write(logs/'unique.json',evidence)
    print('verified',len(all_hashes),hashfile(logs/'correction.json'))

if __name__=='__main__':run()
