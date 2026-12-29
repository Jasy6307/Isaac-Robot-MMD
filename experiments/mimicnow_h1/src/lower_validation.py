"""Measured support, load transfer and complete-foot clearance in PhysX."""
import torch
from .spec import convert
from .c_checks import evaluate as upper_eval


@torch.no_grad()
def evaluate(e,actor,ref,level,path):
    if level<3:
        return upper_eval(e,actor,ref,level,path)
    indices = [e.links.index(side+"_ankle_roll") for side in ("left","right")]
    boxes = []
    for side in ("left","right"):
        col = e.data["bodies"][side+"_ankle_roll"]["colliders"][0]
        points = col["points_h1"]
        half = col["dims_usd"][0]/2
        boxes.append([[points[k][0],y,points[k][2]] for k in ("heel","toe") for y in (-half,half)])
    local = ref.new_tensor(boxes)
    init = e.initial.clone()
    init[:,13:44] = ref[0,18:49]
    e.reset(states=init)
    rows = []
    for i,r in enumerate(ref[1:],1):
        target = actor(e.state(),r.expand(e.count,-1))
        t = e.step(target/e.scale,end_frame=len(ref)-1,min_height=.70)
        feet = e.robot.get_link_transforms()[:,indices]
        pos = convert(feet[:,:,:3]-e.origins[:,None])
        quat = convert(feet[:,:,3:],"quaternion")
        xyz = quat[:,:,None,1:].expand(-1,-1,4,-1)
        a = torch.linalg.cross(xyz,local[None])*2
        sole = pos[:,:,None]+local+quat[:,:,None,:1]*a+torch.linalg.cross(xyz,a)
        rows.append(dict(s=t["s"],s1=t["s1"],contact=t["contact"],sole=sole,
                         term=t["term"],target=t["target"],foot_pair=t["foot_pair"],pd_ratio=t["pd_ratio"]))
        if t["term"].any():
            break
    trace = {k:torch.stack([x[k] for x in rows]).cpu() for k in rows[0]}
    torch.save(trace,path)
    if len(rows)!=len(ref)-1 or trace["term"].any():
        return dict(passed=False,steps=len(rows),reason="termination")
    s = trace["s1"]
    q = s[:,:,13:44]
    ref = ref[1:].cpu()
    error = (q-ref[:,None,18:49]).abs().rad2deg()
    xy = (s[:,:,:2]-ref[:,None,:2]).norm(dim=-1)
    load = trace["contact"][...,2].mean(2)
    contact = load>5
    height = trace["sole"][...,2].amin(-1)
    speed = trace["sole"].diff(dim=0)[...,:2].norm(dim=-1).mean(-1)*30
    mask = contact[1:] & contact[:-1]
    slip = (speed*mask).sum((0,2))/mask.sum((0,2)).clamp_min(1)
    result = dict(steps=len(rows),q_deg=error.mean((0,2)).max().item(),peak_deg=error.max().item(),
                  xy_mean_m=xy.mean(0).max().item(),xy_p95_m=xy.quantile(.95,dim=0).max().item(),
                  min_z=s[:,:,2].min().item(),end_z=s[-30:,:,2].mean(0).min().item(),
                  hold_mps=s[-60:,:,7:9].norm(dim=-1).mean(0).max().item(),
                  slip_mps=slip.max().item(),unsupported=int((~contact.any(-1)).sum()),
                  end_xy=s[-1,:,:2].norm(dim=-1).max().item(),
                  contact_fraction=contact.float().mean((0,2)).min().item())
    ok = (result["q_deg"]<=10 and result["xy_mean_m"]<=.15 and result["xy_p95_m"]<=.30
          and result["slip_mps"]<=.10 and result["hold_mps"]<=.05 and result["end_z"]>.9
          and result["end_xy"]<.05 and not result["unsupported"] and contact[-60:].all().item())
    if level!=5:
        ok = ok and result["contact_fraction"]>=.98
    if level==3:
        result["depth_m"] = (.92853-s[75:105,:,2].mean(0)).min().item()
        result["knee_deg"] = q[75:105,:,[8,21]].mean(0).min().rad2deg().item()
        ok = ok and result["depth_m"]>.10 and result["knee_deg"]>45
    else:
        events = []
        for i in range(4):
            side = i%2
            start = round(30*(.2+i*(1.9 if level==4 else 2.4)))
            window = slice(start+24,start+42)
            fraction = load[window,:,side]/load[window].sum(-1).clamp_min(1)
            y = s[window,:,1]*(1-2*side)
            event = dict(stance=("left","right")[side],shift_m=y.max(0).values.min().item(),
                         load_share=fraction.mean(0).min().item())
            ok = ok and event["shift_m"]>.03 and event["load_share"]>.65
            if level==5:
                air = (~contact[window,:,1-side]) & (height[window,:,1-side]>.015)
                event["lift_m"] = height[window,:,1-side].amax(0).min().item()
                event["clear_frames"] = int(air.sum(0).min())
                event["landed"] = bool(contact[start+47:start+55].all())
                ok = (ok and event["lift_m"]>.025 and event["clear_frames"]>=4
                      and event["landed"] and bool(contact[window,:,side].all()))
            events.append(event)
        result["events"] = events
    return dict(passed=bool(ok),**result)
