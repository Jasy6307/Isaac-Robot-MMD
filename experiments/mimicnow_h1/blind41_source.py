"""U4.1 holdout intake only. No simulation, policy, evaluation, or training inputs."""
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
SRC=ROOT/'U41source'
CMU=[('111_02','单脚鞠躬'),('113_16','耸肩示意'),('114_10','身体伸展'),('139_02','站立换重'),('133_11','行走停下再起步'),('91_18','小心行走观察')]
STYLE=[('GracefulArms_ID','轻柔手臂站姿'),('HandsInPockets_ID','插袋站姿'),('LeanLeft_ID','左倾站姿'),('BentForward_FW','前倾行走'),('Proud_BW','挺胸后退'),('ArmsBySide_SW','垂臂侧移')]
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def write(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def hashfile(path):return sha256(path.read_bytes()).hexdigest()

def isolate():
    new={'CMU':CMU,'STYLE':STYLE}
    for name,rows in new.items():
        old=ROOT/'U4source'/name
        included=read(old/'manifest.json')
        groups={k.split('_')[0] for k,_ in rows}
        prior={p.stem.split('_')[0] for p in old.rglob('*.bvh')}
        assert not groups.intersection(prior) and len(groups)==6
        assert not groups.intersection({m['source'].split('_')[0] for m in included.values()})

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
    for tag,fn,first,prefix in [('CMU',cmu.main,'C','D'),('STYLE',ss.main,'S','N')]:
        d=SRC/tag
        if '--cmu-only' in sys.argv and tag=='STYLE':continue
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
