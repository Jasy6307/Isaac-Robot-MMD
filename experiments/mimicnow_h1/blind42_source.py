"""U4.2 holdout intake only. No simulation, policy, evaluation, or training inputs."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from hashlib import sha256
import json,sys,shutil
import numpy as np
import cmu4_source as cmu
import style4_fetch as sf
import style4_source as ss

ROOT=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
SRC=ROOT/'U42source'
CMU=[('07_04','慢速步行'),('17_06','轻快迈步'),('36_02','前行折返'),('41_02','多向移动'),('134_12','停步起步'),('136_27','踮脚行走')]
STYLE=[('LookUp_ID','抬头站姿'),('PendulumHands_ID','垂手摆臂站姿'),('HighKnees_FW','提膝行进'),('Aeroplane_SW','展臂侧行'),('WideLegs_BW','宽步后退'),('CrowdAvoidance_FW','避让行走')]
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def write(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def hashfile(path):return sha256(path.read_bytes()).hexdigest()

def isolate():
    new={'CMU':CMU,'STYLE':STYLE}
    for name,rows in new.items():
        old=[ROOT/tag/name for tag in ('U4source','U41source')]
        included=[m for d in old for m in read(d/'manifest.json').values()]
        groups={k.split('_')[0] for k,_ in rows}
        prior={p.stem.split('_')[0] for d in old for p in d.rglob('*.bvh')}
        assert not groups.intersection(prior) and len(groups)==6
        assert not groups.intersection({m['source'].split('_')[0] for m in included})

def download():
    isolate()
    SRC.mkdir(exist_ok=True)
    cmu.out=SRC/'CMU'
    sf.HERE=ss.HERE=SRC/'STYLE'
    sf.HERE.mkdir(exist_ok=True)
    cmu.out.mkdir(exist_ok=True)
    for name in ('directory.zip','zenodo.json','raw/Frame_Cuts.csv'):
        dest=sf.HERE/name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():shutil.copyfile(ROOT/'U4source/STYLE'/name,dest)
    for name in ('READMEFIRST.txt','cmu-mocap-index-text.txt'):
        dest=cmu.out/name
        if not dest.exists():shutil.copyfile(ROOT/'U4source/CMU'/name,dest)
    sf.CHOICE=ss.CHOICE=STYLE
    cmu.selections=CMU
    if '--download' in sys.argv:
        for trial,_ in CMU:
            rel='data/'+trial.split('_')[0].zfill(3)+'/'+trial+'.bvh'
            body=cmu.get(rel)
            print('CMU',trial,len(body),flush=True)
        sf.main()

def normalize():
    for tag,fn,first,prefix in [('CMU',cmu.main,'C','E'),('STYLE',ss.main,'S','P')]:
        d=SRC/tag
        if any(d.glob(prefix+'*.npz')):raise FileExistsError(d)
        fn()
        manifest=read(d/'manifest.json')
        remap={prefix+k[1:]:m for k,m in manifest.items()}
        assert len(remap)==6
        for k,m in remap.items():
            src=d/(first+k[1:]+'.npz')
            src.rename(d/(k+'.npz'))
        write(d/'manifest.json',remap)

if __name__=='__main__':
    download()
    if '--normalize' in sys.argv:normalize()
