"""Closed-loop gates. All coordinates come from PhysX, no root alignment after reset."""
import torch
from .kinematics import Kinematics
from .spec import convert


@torch.no_grad()
def evaluate(env,actor,ref,level,path):
    fk = Kinematics(env.data).to(env.device).float()
    init = env.initial.clone()
    init[:,13:44] = ref[0,18:49]
    env.reset(states=init)
    stored = []
    idx = [env.links.index(s+"_"+link) for s in ("left","right")
           for link in ("shoulder_pitch","hand","ankle_roll")]
    points = torch.tensor([[env.data["bodies"][s+"_ankle_roll"]["colliders"][0]["points_h1"][k]
                            for k in ("heel","forefoot")] for s in ("left","right")],device=env.device)
    def geometry():
        raw = env.robot.get_link_transforms()[:,idx].reshape(env.count,2,3,7)
        p = convert(raw[...,:3]-env.origins[:,None,None,:])
        quat = convert(raw[:,:,2,3:],"quaternion")
        xyz = quat[:,:,None,1:].expand(-1,-1,2,-1)
        a = torch.linalg.cross(xyz,points[None])*2
        feet = p[:,:,2:3]+points+quat[:,:,None,:1]*a+torch.linalg.cross(xyz,a)
        return p[:,:,1]-p[:,:,0],feet
    prev = None
    for i,r in enumerate(ref[1:],1):
        s = env.state()
        target = actor(s,r.expand(env.count,-1))
        out = env.step(target/env.scale,end_frame=len(ref)-1,min_height=.72)
        hands,feet = geometry()
        if prev is None:
            # Initial root pose is defined analytically because PhysX defers link refresh after reset.
            zero = init[:,:3]*0
            rot = torch.eye(3,device=env.device).expand(env.count,3,3)
            root,_,_,_ = fk(init[:,:3],rot,zero,zero,init[:,13:44],init[:,44:])
            prev = root[:,[fk.names.index(s+"_ankle_roll") for s in ("left","right")],None]+points
        slip = (feet-prev)[...,:2].norm(dim=-1)*30
        prev = feet
        stored.append(dict(s=s,s1=out["s1"],target=out["target"],a=out["a"],contact=out["contact"],
                           hands=hands,feet=feet,slip=slip,term=out["term"],pd_ratio=out["pd_ratio"]))
        if out["term"].any():
            break
    trace = {k:torch.stack([t[k] for t in stored]).cpu() for k in stored[0]}
    torch.save(trace,path)
    if len(stored)!=len(ref)-1 or trace["term"].any():
        return dict(passed=False,steps=len(stored),reason="early termination")
    s = trace["s1"]
    q = s[:,:,13:44]
    mae = (q-ref[1:,None,18:49].cpu()).abs().rad2deg()
    xy = s[:,:,:2].norm(dim=-1)
    support = trace["contact"][...,2].mean(2)>5
    slip = (trace["slip"].mean(-1)*support).sum((0,2))/support.sum((0,2)).clamp_min(1)
    h = trace["hands"]
    gates = dict(q_deg=mae.mean((0,2)).max().item(),xy_mean_m=xy.mean(0).max().item(),
                 xy_p95_m=xy.quantile(.95,dim=0).max().item(),slip_mps=slip.max().item(),
                 hold_mps=s[-60:,:,7:9].norm(dim=-1).mean(0).max().item(),
                 contact_fraction=support.float().mean((0,2)).min().item(),
                 end_hand_z=h[-30:,:,:,2].mean(0).max().item(),min_z=s[:,:,2].min().item(),
                 peak_joint_deg=mae.max().item(),steps=len(s))
    ok = (gates["q_deg"]<=10 and gates["xy_mean_m"]<=.15 and gates["xy_p95_m"]<=.30
          and gates["slip_mps"]<=.10 and gates["hold_mps"]<=.05 and gates["contact_fraction"]>=.98
          and gates["end_hand_z"]<-.30)
    if level==1:
        hold = h[89:120]
        gates.update(forward_m=hold[...,0].amin().item(),height_error_m=hold[...,2].abs().amax().item())
        ok = ok and gates["forward_m"]>.32 and gates["height_error_m"]<.08
    if level==2:
        for side,j,sign,start in [("left",11,1,38),("right",24,-1,152)]:
            segment = q[start:start+45]
            wrist = segment[:,:,j+5]
            swing = (wrist.amax(0)-wrist.amin(0)).min().item()
            turns = ((wrist[1:]*wrist[:-1])<0).sum(0).min().item()
            yaw = (sign*segment[:,:,3]).mean(0).min().item()
            lift = h[start:start+45,:,int(sign<0),2].mean(0).min().item()
            gates[side] = dict(swing_rad=swing,zero_crossings=turns,yaw_rad=yaw,lift_m=lift)
            ok = ok and swing>.3 and turns>=3 and yaw>.25 and lift>.04
    return dict(passed=ok,**gates)
