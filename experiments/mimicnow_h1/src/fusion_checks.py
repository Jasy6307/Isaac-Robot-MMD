"""Apply the T1–T8 physical checks to each environment in H1 coordinates."""
import json
import torch
from .robot import load as load_robot
from .kinematics import Kinematics
from tests.physics_checks import rotation


def score_row(k, t, reference, row, fk, off):
    m = dict(steps=len(t["s1"]), planned=len(reference)-1,
             terminated=bool(t["term"][:,row].any() or len(t["s1"])!=len(reference)-1))
    s=t['s1'][:,row]
    n=len(s)
    if n != m["steps"] or not torch.isfinite(s).all() or not torch.equal(t["s"][1:],t["s1"][:-1]):
        raise ValueError("Invalid or discontinuous trace")
    r=reference[1:n+1]
    q=s[:,13:44]
    err=(q-r[:,18:49]).abs().rad2deg()
    xy=(s[:,:2]-r[:,:2]).norm(dim=1)
    load=t['contact'][:,row,:,:,2].mean(1)
    c=load>5
    sole=t['sole'][:,row]
    mask=c[1:]&c[:-1]
    slip=sole.diff(dim=0)[...,:2].norm(dim=-1).mean(-1)[mask].mean()*30
    m.update(start=off,q_deg=float(err.mean()),peak_deg=float(err.max()),xy=float(xy.mean()),p95=float(xy.quantile(.95)),slip=float(slip),min_z=float(s[:,2].min()),end_xy=float(s[-1,:2].norm()),hold_speed=float(s[-60:,7:9].norm(dim=-1).mean()))
    pos=fk(s[:,:3],rotation(s[:,3:7]),s[:,7:10],s[:,10:13],s[:,13:44],s[:,44:])[0]
    hands=torch.stack([pos[:,fk.names.index(a+'_hand')]-pos[:,fk.names.index(a+'_shoulder_pitch')] for a in ('left','right')],1)
    bad=[]
    if m['terminated']:bad.append('termination')
    if m['q_deg']>10 or m['xy']>.15 or m['p95']>.30:bad.append('tracking')
    if slip>.10 or not c.any(-1).all():bad.append('support')
    if not m['terminated'] and (m['hold_speed']>.05 or m['end_xy']>=.05 or s[-30:,2].mean()<=.9 or not c[-60:].all()):bad.append('finish')
    if k in [1,2,3,6,8]:
        knees=[]
        for i in range(3 if k==3 else 1):
            a=75+180*i+30*(k==8)
            if n<a+30:bad.append('no squat');break
            angles=q[a:a+30,[8,21]].mean(0).rad2deg()
            knees.append(float(angles.mean()))
            if (angles-r[a,26].rad2deg()).abs().max()>10 or n<a+99 or q[a+85:a+99,[8,21]].abs().rad2deg().max()>10:bad.append('squat')
        m['knees']=knees
    if k in [4,5,7,8]:
        events=[]
        for i in range(10 if k==5 else 4):
            rate=1.5 if k==4 else 1
            def frame(dt):return round(30*((.2+2.4*i+dt)/rate+7*(k==8)))
            w=slice(frame(.8),frame(1.4))
            if n<frame(1.83):bad.append('missing steps');break
            j=i%2
            h=sole[w,1-j,:,2].amin(-1)
            air=int(((h>.015)&~c[w,1-j]).sum())
            share=float((load[w,j]/load[w].sum(-1).clamp_min(1)).mean())
            shift=float((s[w,1]*(1-2*j)).max())
            ok=bool(h.max()>.025 and air>=4 and share>.65 and shift>.03 and c[w,j].all() and c[frame(1.57):frame(1.83)].all())
            if not ok:bad.append('step '+str(i+1))
            events.append(dict(lift=float(h.max()),clear=air,share=share,shift=shift,ok=ok))
        m['events']=events
    elif c.float().mean()<.98:bad.append('contact')
    if k==6 and n>=120:
        h=hands[89:120]
        m.update(reach=float(h[...,0].min()),height_error=float(h[...,2].abs().max()))
        if m['reach']<=.32 or m['height_error']>=.08:bad.append('arms')
    if k==7:
        for j,a in enumerate([38,152]):
            if n<a+45:bad.append('wave missing');break
            x=q[a:a+45,16+13*j]
            swing=float(x.max()-x.min())
            turns=int((x[1:]*x[:-1]<0).sum())
            lift=float(hands[a:a+45,j,2].mean())
            yaw=float(q[a:a+45,3].mean()*(1-2*j))
            m['wave'+str(j)]=[swing,turns,lift,yaw]
            if swing<=.30 or turns<3 or lift<=.04 or yaw<=.25:bad.append('wave '+str(j+1))
    m.update(passed=not bad,fail=bad)
    return m


def score_folder(folder):
    fk = Kinematics(load_robot()).float()
    report = json.loads((folder/"result.json").read_text(encoding="utf8"))
    off = 0
    for k in range(1,9):
        trace = torch.load(folder/f"actual{k}.pt", weights_only=True, map_location="cpu")
        ref = torch.load(folder/f"ref{k}.pt", weights_only=True, map_location="cpu")
        rows = [score_row(k, trace, ref, j, fk, off) for j in range(trace["s1"].shape[1])]
        item = dict(rows[0], environments=rows)
        item["passed"] = all(x["passed"] for x in rows)
        report["metrics"][str(k)] = item
        off += item["steps"]
    return report
