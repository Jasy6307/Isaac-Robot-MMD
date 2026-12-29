"""Record all inputs and checksums of a sealed U4.2 holdout. No controller calls."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from datetime import datetime
from blind42_source import ROOT,SRC,read,write,hashfile,isolate
import numpy as np

def seal():
    isolate()
    out=ROOT/'U42blind'
    if (out/'seal.json').exists():raise FileExistsError('This split is already sealed')
    bank=read(out/'manifest.json')
    lib=read(out/'library/library.json')
    code=Path(__file__).resolve().parent
    files=[out/'manifest.json',out/'library/library.json',out/'library/states.npy',out/'library/contacts.npy',out/'README.md']
    files.extend(code/m for m in ('cmu4_source.py','style4_fetch.py','style4_source.py','u4_prepare.py','src/u4_ik.py','src/u4_check.py','src/motion_library.py','blind42_source.py','blind42_prepare.py','blind42_seal.py'))
    files.extend([SRC/'CMU/READMEFIRST.txt',SRC/'CMU/cmu-mocap-index-text.txt',SRC/'STYLE/raw/Frame_Cuts.csv',SRC/'STYLE/zenodo.json',SRC/'STYLE/directory.zip'])
    old={hashfile(p) for directory in ('U4source','U41source') for p in (ROOT/directory).rglob('*.bvh')}
    trials=set()
    groups={}
    for tag in ('CMU','STYLE'):
        base=SRC/tag
        files.append(base/'manifest.json')
        oldgroups={p.stem.split('_')[0] for directory in ('U4source','U41source') for p in (ROOT/directory/tag).rglob('*.bvh')}
        group=[]
        for key,m in read(base/'manifest.json').items():
            path=base/(m['source']+'.bvh') if tag=='CMU' else base/'raw'/m['source']
            raw=hashfile(path)
            g=path.stem.split('_')[0]
            assert raw==m['sha256'] and raw not in old|trials and g not in oldgroups and g not in group
            trials.add(raw)
            group.append(g)
            files.extend([path,base/(key+'.npz'),out/(key+'.npz'),out/(key+'.json')])
            assert hashfile(base/(key+'.npz'))==bank[key]['input_hash'] and hashfile(out/(key+'.npz'))==bank[key]['ref_hash']
            assert read(out/(key+'.json'))==bank[key]
            data=np.load(out/(key+'.npz'))
            assert np.isfinite(data['x']).all() and np.isfinite(data['poses']).all()
        groups[tag]=dict(held_out=group,excluded=sorted(oldgroups))
    assert len(bank)==len(trials)==len(lib['clips'])==12
    for k,d in lib['files'].items():assert hashfile(out/'library'/k)==d
    archive={str(p.relative_to(code.parents[1]).as_posix()):hashfile(p) for p in files}
    write(out/'seal.json',dict(created=datetime.now().astimezone().isoformat(),usage='independent test only',
        group_split=groups,source_sha256=sorted(trials),files=archive))
    print('seal',hashfile(out/'seal.json'))
    print('manifest',hashfile(out/'manifest.json'))
    print('library',hashfile(out/'library/library.json'))

if __name__=='__main__':seal()
