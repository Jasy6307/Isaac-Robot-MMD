"""U4.3 native recordings. Split by source before any fitting or rollout."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json, sys, shutil, time
from concurrent.futures import ThreadPoolExecutor
import cmu4_source as cmu
import style4_fetch as sf
import style4_source as ss
from blind42_source import read,write,hashfile,ROOT

TRAIN=[
('16_08','慢跑急停'),('16_41','慢跑左转'),('16_43','慢跑右转'),('16_57','慢跑刹停'),
('69_34','倒走转身'),('69_38','连续倒走转身'),('69_50','侧行后退'),('91_17','快走'),
('104_09','慢跑停步'),('104_27','直角转弯'),('104_56','奔跑制动'),('111_01','后退'),
('127_05','跑步急停'),('127_15','奔跑左转'),('127_16','奔跑右转'),('127_17','跑停再跑'),
('127_19','急停再跑'),('131_02','起步行走停止'),('133_12','行走停步再走'),('133_24','曲折行走'),
('136_25','自然后退'),('141_31','后退行走'),('143_39','倒走'),('36_09','行走转身折返')]
STYLES=[('Rushed_FW','匆忙前行'),('BigSteps_BW','大步后退'),('StartStop_FW','走走停停'),
        ('Heavyset_TR1','沉重步态转换'),('Stiff_SW','僵直侧移'),('Angry_FR','快速前跑'),
        ('LeanBack_BW','后仰倒走'),('Monk_BW','收臂后退')]
# The reserve is fixed independently of training or metrics. No easy idle clips.
BLIND=[('08_07','夸张跨步'),('09_12','多向步行'),('35_19','慢跑'),('39_11','转身折返'),
       ('47_01','前行回转'),('76_11','快速大步后退'),('105_17','快速步行'),('128_05','跑停再跑')]
HELD=[('Elated_FW','轻快前行'),('Depressed_BW','低头后退'),('RaisedRightArm_SW','举右臂侧移'),
      ('Strutting_FW','昂首迈步'),('LeanRight_BW','右倾后退'),('ShieldedLeft_TR1','左侧防护步态转换'),
      ('SwingArmsRound_FW','绕臂前行'),('DuckFoot_FR','外八字前跑')]

def plan(hold):
    return dict(CMU=BLIND if hold else TRAIN,STYLE=HELD if hold else STYLES)
def select():
    for name in ('CMU','STYLE'):
        prior={p.stem for tag in ('U4source','U41source','U42source') for p in (ROOT/tag/name).rglob('*.bvh')}
        tr={k for k,v in plan(False)[name]}
        assert tr.isdisjoint(prior)
        seen={k.split('_')[0] for k in (prior|tr)}
        fresh={k.split('_')[0] for k,v in plan(True)[name]}
        assert len(fresh)==8 and fresh.isdisjoint(seen)
    dest=ROOT/'U43split'
    dest.mkdir(exist_ok=True)
    p=dest/'plan.json'
    data=json.loads(json.dumps(dict(train=plan(False),reserved=plan(True))))
    if not p.exists():write(p,data)
    assert read(p)==data
    print('SPLIT',hashfile(p),flush=True)
def fetch(hold):
    select()
    dest=ROOT/('U43testsource' if hold else 'U43source')
    for k in ('CMU','STYLE'):(dest/k).mkdir(exist_ok=True,parents=True)
    cmu.out=dest/'CMU'
    sf.HERE=ss.HERE=dest/'STYLE'
    cmu.selections=plan(hold)['CMU']
    sf.CHOICE=ss.CHOICE=plan(hold)['STYLE']
    for name in ('STYLE/directory.zip','STYLE/zenodo.json','STYLE/raw/Frame_Cuts.csv','CMU/READMEFIRST.txt','CMU/cmu-mocap-index-text.txt'):
        f=dest/name
        f.parent.mkdir(exist_ok=True)
        if not f.exists():shutil.copyfile(ROOT/'U4source'/name,f)
        assert hashfile(f)==hashfile(ROOT/'U4source'/name)
    def member(t):
        k=t[0]
        for i in range(3):
            try:
                b=cmu.get('data/'+k.split('_')[0].zfill(3)+'/'+k+'.bvh')
                print(k,len(b),flush=True)
                return
            except Exception:
                if i==2:raise
                time.sleep(2)
    if '--download' in sys.argv:
        with ThreadPoolExecutor(3) as exe:list(exe.map(member,cmu.selections))
        sf.main()
    for folder,fn,old,key in [(cmu.out,cmu.main,'C','H' if hold else 'A'),(ss.HERE,ss.main,'S','K' if hold else 'B')]:
        if (folder/'manifest.json').is_file() and all(k.startswith(key) for k in read(folder/'manifest.json')):
            continue
        fn()
        m=read(folder/'manifest.json')
        for k in m:(folder/(k+'.npz')).rename(folder/(key+k[1:]+'.npz'))
        write(folder/'manifest.json',{key+k[1:]:v for k,v in m.items()})
    seen={hashfile(p) for tag in ('U4source','U41source','U42source')+ (('U43source',) if hold else ()) for p in (ROOT/tag).rglob('*.bvh')}
    assert all(hashfile(p) not in seen for p in dest.rglob('*.bvh'))
    print("RAW VERIFIED",dest,len(list(dest.rglob('*.bvh'))))
if __name__=='__main__':
    if '--plan' in sys.argv:select()
    else:fetch('--new' in sys.argv)
