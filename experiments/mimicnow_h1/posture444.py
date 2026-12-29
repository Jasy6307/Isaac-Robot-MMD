"""Report challenging native events on measured replica 0, including missed reference frames."""
import numpy as np
from bank44 import ROOT,HERE,digest,save,read
from eval443 import reference
from pathlib import Path
U=ROOT/'U444'
BASE=ROOT/'U443'
def angles(x):
    return np.rad2deg(np.arccos(x[:,11].clip(-1.,1.))),np.rad2deg(x[:,[33,46]])
def summarize(data):
    rows=[v for v in data.values() if v['frames']>=3]
    report=dict(n=len(rows),ids=[v['id'] for v in rows],planned=sum(v['frames'] for v in rows))
    for side in ('before','after'):
        fields=[r[side] for r in rows]
        n=sum(f['observed'] for f in fields)
        report[side]=dict(passed=sum(f['passed'] for f in fields),all16=sum(f['all16'] for f in fields),
            observed=n,coverage=n/report['planned'],within_5deg=sum(f['within'] for f in fields)/report['planned'],
            missed=report['planned']-n,failed=[v['id'] for v in rows if not v[side]['passed']],
            **{key:(sum(f[key] for f in fields)/n if n else None) for key in (
            'tilt_error','twist_error','target_inclination','measured_inclination','target_twist','measured_twist')})
    return report

def calculate():
    folders=[BASE/'eval',U/'eval']
    a,b=audits=[read(f/'audit.json') for f in folders]
    plan=read(folders[1]/'plan.json')
    data={s:{} for s in ('tilt','twist','both')}
    m=read(BASE/'library/manifest.json')
    assert all(v['verified'] for v in audits) and b['model']==read(U/'locked.json')['model']
    for name,info in plan.items():
        g,key=name.split('_')
        if g not in ('fix','new'):continue
        n=m[key]['native_steps']
        target=reference(info)[1:n+1].astype(float)
        tilt,twist=angles(target)
        large=tilt>=15.
        peak=abs(twist).max(axis=1)>=45.
        masks=dict(tilt=large,twist=peak,both=large&peak)
        for group,mask in masks.items():
            data[group][key]=dict(id=key,frames=int(mask.sum()))
        for side,folder,summary in zip(('before','after'),folders,audits):
            record=summary['items'][name]
            file=folder/(name+'.npz')
            assert digest(file)==record['sha256'] and record['ref_hash']==info['ref_hash']
            with np.load(file,allow_pickle=False) as f:
                actual=f['x'][1:n+1].astype(float)
            assert len(actual)==min(n,record['durations'][0])
            t=len(actual)
            inc,arms=angles(actual)
            a1=target[:t,9:12]
            a2=actual[:,9:12]
            angle=np.rad2deg(np.arccos(((a1*a2).sum(1)/(np.linalg.norm(a1,axis=1)*np.linalg.norm(a2,axis=1))).clip(-1,1)))
            err=abs(arms-twist[:t]).max(1)
            for group,mask in masks.items():
                observed=mask[:t]
                ok=observed.copy()
                if group!='twist':ok&=angle<=5
                if group!='tilt':ok&=err<=5
                outcome=record['outcomes']
                data[group][key][side]=dict(observed=int(observed.sum()),within=int(ok.sum()),passed=sum(outcome)>=8,
                    all16=sum(outcome)==16,tilt_error=float(angle[observed].sum()),twist_error=float(err[observed].sum()),
                    target_inclination=float(tilt[:t][observed].sum()),measured_inclination=float(inc[observed].sum()),
                    target_twist=float(abs(twist[:t][observed]).max(1).sum()),
                    measured_twist=float(abs(arms[observed]).max(1).sum()))
    assert len(data['both'])==111
    report={g:summarize(v) for g,v in data.items()}
    assert [v['n'] for v in report.values()]==[31,26,7]
    save(U/'posture.json',dict(before=a['model'],after=b['model'],metrics=report,per_clip=data,
        code=digest(Path(__file__)),definition='Native target frames only, >=3 per motion. Inclination >=15 deg, '
        'either twist magnitude >=45 deg, or simultaneous. First measured origin. Tilt is local gravity-axis '
        'error. Twist error is the worse side. within_5deg divides frames meeting corresponding error(s) by '
        'all planned event frames including unobserved. Angular means divide by observed frames only. '
        'Per-clip angle fields are sums. Pass counts refer to the whole motion, 8 of 16 or more.'))
    for name,v in report.items():print(name,v)
if __name__=='__main__':calculate()
