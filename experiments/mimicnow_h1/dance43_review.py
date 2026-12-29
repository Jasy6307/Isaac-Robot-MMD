"""Bundle measured-only per-frame plots and the same-clock three-way comparison."""
from pathlib import Path
import json
import re
import sys
import subprocess
import shutil

import numpy as np
import torch
from src.u41 import IDX
from src.robot import load
from src.motion_library import digest
from night import ROOT,RUNS

fixed='--fixed' in sys.argv[1:]
run=RUNS/('U43danceFix' if fixed else 'U43dance')
media=ROOT/'media/recordings'
policies=['U3','U42','U43']


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def main():
    root=run/'inputs' if fixed else RUNS/'U3dance_v2'
    bank=read(root/'manifest.json')
    audit=read(run/'audit.json')
    qa=read(run/'reference_check.json')
    for path,h in qa['inputs'].items():
        assert digest(ROOT/path)==h,path
    videos=read(run/'videos.json')
    assert videos['audit']==digest(run/'audit.json')
    video_script=digest(Path(__file__).with_name('dance43_video.py'))
    if fixed:
        assert video_script==videos['script'] and qa['passed']
    else:
        assert videos['script'] in (video_script,'74054d178b9f706ea8f0dc808b64184dc808d219fd106f8b4dfa9f17133c8c3b')
    assert digest(Path(__file__).with_name('dancefix_results.py' if fixed else 'dance43_audit.py'))==audit['script']
    for mode,record in videos['videos'].items():
        assert Path(record['file']).parent==media and digest(Path(record['file']))==record['sha256']
        assert [x['key'] for x in record['timeline']]==list(bank)
        for cut in record['timeline']:
            assert cut['repeat']==(2 if mode=='slow' else 1)
            for tag,count in cut['real'].items():
                group='before' if tag=='old_U43' else 'runs'
                version='U43' if tag.endswith('_U43') else tag
                assert count==(180 if tag.endswith('ref') else audit[group]['main'][version]['items'][cut['key']]['steps'])
    names=[a['child'] for a in load()['joints']]
    assert len(IDX)==15 and all(any(t in names[i] for t in ('waist','hip','knee','ankle')) for i in IDX)
    upper=[i for i in range(31) if i not in IDX]
    records=[]
    pooled={p:[] for p in policies}
    for k,m in bank.items():
        path=root/(k+'.npz')
        assert digest(path)==m['hash']==qa['clips'][k]['reference_sha256']
        x=np.load(path)['x']
        shared=min(120,*(audit['runs']['main'][p]['items'][k]['steps'] for p in policies))
        row=dict(key=k,name=m['name'],source=[m['start'],m['end']],common=shared,items={})
        for tag in policies:
            f=run/tag/'main'/(k+'.pt')
            r=audit['runs']['main'][tag]['items'][k]
            assert digest(f)==r['sha256']
            trace=torch.load(f,weights_only=True,map_location='cpu')
            s=trace['s1'][:,0].numpy()
            ref=x[1:1+len(s)]
            angles=np.rad2deg(abs(s[:,13:44]-ref[:,18:49]))
            xy=100*np.linalg.norm(s[:,:2]-ref[:,:2],axis=1)
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(s[:,4:6]**2).sum(1),-1,1)))
            assert np.isclose(xy.mean(),100*r['xy_m'])
            y=np.column_stack([xy,angles.mean(1),tilt,angles[:,IDX].mean(1),angles[:,upper].mean(1),s[:,2]*100])
            pooled[tag].append(y[:shared])
            assert len(s)==r['steps']
            row['items'][tag]=dict(frames=y.astype(float).round(4).tolist(),shared_mean=y[:shared].mean(0).tolist())
        if fixed:
            old=audit['before']['main']['U43']['items'][k]['steps']
            new=audit['runs']['main']['U43']['items'][k]['steps']
            row['note']=f"U4.3 实测从 {old} 步变为 {new} 步。修复后近地滑速 {qa['clips'][k]['qa']['slip_mps']*100:.2f} cm/s。图表仅显示修复后的实测。"
        records.append(row)
    means={p:np.concatenate(xs).mean(0).tolist() for p,xs in pooled.items()}
    for p,values in means.items():
        a=audit['paired']['main']['all']['active'][p]['pooled']
        assert np.isclose(values[0],a['xy_m']*100) and np.isclose(values[1],a['q_deg'])
    packet=dict(columns=['xy_cm','q_deg','tilt_deg','waist_legs_deg','arms_neck_deg','height_cm'],clips=records,
                averages=means,videos={k:dict(name=Path(v['file']).name,parts=v['timeline']) for k,v in videos['videos'].items()})
    tpl=Path(__file__).with_name('dance43_review.html').read_text(encoding='utf8')
    if fixed:
        tpl=tpl.replace('四段舞蹈复测','修复后四段舞蹈复测').replace('原始四段参考','四段修复参考')
        tpl=tpl.replace('四段均有离线碰撞与动力学警告。','四段均已通过离线参考质检。')
        tpl=tpl.replace('参考与 U4.3</button>', '参考与 U4.3</button><button data-mode="before">U4.3 修复前后</button><button data-mode="targets">参考修复前后</button>')
        tpl=tpl.replace('半速版在最后一版终止后保留 0.4 秒仿真时间。','修复前后对照左为原版，右为修复版。')
        tpl=re.sub(r'const notes=\[.*?\]\n','const notes=data.clips.map(c=>c.note)\n',tpl)
    assert tpl.count('/*DATA*/')==1
    page=tpl.replace('/*DATA*/',json.dumps(packet,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c'))
    if shutil.which('node'):
        script,=re.findall(r'<script>(.*?)</script>',page,re.S)
        subprocess.run(['node','--check'],input=script.encode('utf8'),check=True)
    output=media/('Anon_H1_U43_dance_fixed.html' if fixed else 'Anon_H1_U43_dance.html')
    if fixed:assert not output.exists()
    output.write_text(page,encoding='utf8')
    evidence={p:digest(run/p) for p in ('videos.json','audit.json','reference_check.json','render/render.json')}
    review=dict(page=digest(output),data=packet,evidence=evidence)
    (run/'review.json').write_text(json.dumps(review,indent=2,ensure_ascii=False),encoding='utf8')
    print('COMMON',means)
    print('PASS',output)
if __name__=='__main__':
    main()
