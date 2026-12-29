"""Runtime gates for the small-batch H1 PhysX adapter."""
import json
from hashlib import sha256
import numpy as np
import torch
from src.kinematics import Kinematics
from src.spec import BASE, convert, split


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def rotation(q):
    w,x,y,z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).reshape(-1,3,3)


def verify(e,dest):
    robot = e.robot
    fk = Kinematics(e.data).float().to(e.device)
    order = [e.links.index(n) for n in fk.names]
    names = [j["child"] for j in e.data["joints"]]
    metrics = dict(envs=e.count,device=torch.cuda.get_device_name(),gpu_dynamics=e.gpu,
                   root=e.links[0],dofs=e.names,links=e.links,read=e.read_order,write=e.write_order,
                   scale=e.scale.tolist(),inputs=e.data["sha256"],files={})
    for f in ("stage_b.py","src/physx_env.py","src/robot.py","src/spec.py","src/kinematics.py",
              "configs/anon_v4.json","configs/h1.yaml","tests/physics_checks.py"):
        metrics["files"][f] = sha256((BASE/f).read_bytes()).hexdigest()
    def report(**values):
        metrics.update(values)
        print("CHECK",values,flush=True)
    def compare():
        s = split("state",e.state())
        p,r,_,_ = fk(s["p"],rotation(s["wxyz"]),s["v"],s["omega"],s["q"],s["qd"])
        links = robot.get_link_transforms()[:,order,:]
        actual = convert(links[:,:,:3]-e.origins[:,None])
        actual_r = rotation(convert(links[:,:,3:],"quaternion").reshape(-1,4)).reshape_as(r)
        return [(actual-p).norm(dim=-1).max().item(),(actual_r-r).abs().max().item()]
    errors = {}
    for method,key in [("limits","limits"),("stiffnesses","kp"),("dampings","kd"),
                       ("max_forces","effort"),("max_velocities","velocity")]:
        values = getattr(robot,"get_dof_"+method)().cpu()[:,e.read_order]
        ref = torch.tensor([j[key] for j in e.data["joints"]])
        errors[key] = (values-ref).abs().max().item()
    mass = robot.get_masses().reshape(e.count,-1).cpu()
    mass_err = (mass-torch.tensor([e.data["bodies"][n]["mass"] for n in e.links])).abs().max().item()
    report(parameters=errors,mass_error_kg=mass_err,total_kg=mass[0].sum().item())
    zero = torch.zeros_like(e.previous)
    air = e.initial.clone()
    air[:,2] += .5
    traces = []
    diffs = []
    def run(a,**kw):
        t = e.step(a,**kw)
        check(all(torch.isfinite(v).all() for v in t.values()),"nonfinite sample")
        traces.append(t)
        return t
    for axis in range(31):
        values = []
        for sign in [1,-1]:
            e.reset(states=air)
            q = zero.clone()
            q[:,axis] = sign*.05
            step = run(q/e.scale)
            values.append(step["s1"][:,13+axis])
            diffs.append(compare())
        metrics.setdefault("axis_response_rad",{})[names[axis]] = (values[0]-values[1]).min().item()
    report(min_response=min(metrics["axis_response_rad"].values()),fk_max=np.max(diffs,axis=0).tolist())
    # Short flight with a nontrivial pose and moving root.
    pose = air.clone()
    pose[:,3:7] = pose.new_tensor([.8,0.,0.,.6])
    pose[:,7:13] = pose.new_tensor([.1,.2,.3,.04,.05,.06])
    pose[:,13:44] = torch.linspace(-.04,.04,31,device=e.device)
    pose[:,44:] = .03
    e.reset(states=pose)
    t = run(zero)
    report(reset_error=(t["s"]-pose).abs().max().item(),moving_fk=compare(),
           flight_dvz=(t["s1"][:,9]-pose[:,9]).mean().item())
    # Fixed feedback controller for short stand. No position writes during rollout.
    e.reset()
    start = e.sim.get_physics_step_count()
    stand = []
    ends = torch.full_like(e.frame,61)
    ends[0] = 60
    for i in range(60):
        x = e.state()
        a = zero.clone()
        pitch = (.45*x[:,0]+.14*x[:,7]).clamp(-.08,.08)
        for side in ("left","right"):
            j = names.index(side+"_ankle_pitch")
            a[:,j] = pitch/e.scale[j]
        stand.append(run(a,end_frame=ends))
        if i==29:
            check(e.sim.get_physics_step_count()-start==120,"1 second clock")
    elapsed = e.sim.get_physics_step_count()-start
    z = torch.stack([s["s1"] for s in stand])
    forces = torch.stack([s["contact"] for s in stand])
    loads = forces[10:,:,:,:,2].mean((0,2))
    report(steps=elapsed,dt=e.sim.get_physics_dt(),stand_min_z=z[:,:,2].min().item(),
           stand_pd_peak_ratio=max(t["pd_ratio"].abs().max().item() for t in stand),
           stand_max_xy=z[:,:,:2].norm(dim=-1).max().item(),stand_load_N=loads.tolist(),
           stand_fk=compare())
    np.savez_compressed(dest/"stand.npz",states=z.cpu().numpy(),forces=forces.cpu().numpy())
    # Selective reset, refreshing one row while all other environments retain their states.
    saved = stand[-1]["s1"].clone()
    e.reset(e.ids[:1],air[:1])
    t = run(zero,time_limit=61)
    check(torch.equal(saved,stand[-1]["s1"]) and stand[-1]["clip_end"][0] and
          not stand[-1]["clip_end"][1:].any() and t["timeout"][1:].all() and
          not stand[-1]["term"].any() and t["f"][0]==0 and t["a_prev"][0].abs().max()==0,
          "lost terminal state")
    torch.testing.assert_close(t["s"][0],air[0],atol=1e-5,rtol=0)
    torch.testing.assert_close(t["s"][1:],saved[1:],atol=1e-5,rtol=0)
    # Drop, one-foot support, and isolated foot-to-foot collision in flight.
    drop = e.initial.clone()
    drop[:,2] += .08
    e.reset(states=drop)
    falls = [run(zero) for _ in range(12)]
    loads_drop = torch.stack([t["contact"][...,2].sum(-1) for t in falls])
    report(landing_peak_N=loads_drop.amax((0,2)).tolist(),drop_final_z=falls[-1]["s1"][:,2].tolist())
    supports = []
    for side in ("left","right"):
        trial = e.initial.clone()
        for joint,value in (("hip_pitch",-.45),("knee_pitch",.9),("ankle_pitch",-.45)):
            trial[:,13+names.index(side+"_"+joint)] = value
        e.reset(states=trial)
        st = [run(trial[:,13:44]/e.scale) for _ in range(3)]
        supports.append(torch.stack([t["contact"][...,2] for t in st]).mean((0,2)))
    report(support_load_N=torch.stack(supports).tolist())
    trial = air.clone()
    trial[0,13+names.index("left_hip_roll")] = .043
    trial[0,13+names.index("right_hip_roll")] = -.043
    e.reset(states=trial)
    impact = run(trial[:,13:44]/e.scale)
    report(foot_collision_N=impact["foot_pair"].norm(dim=-1).amax(1).tolist())
    if e.count>1:
        # Intentionally overlap two airborne articulations, with a 2 cm offset.
        # Without collision groups this would cause large separation impulses.
        stacked = air.clone()
        stacked[1,:3] += convert(e.origins[0]-e.origins[1])
        stacked[1,0] += .02
        e.reset(states=stacked)
        test = run(zero)
        speed_delta = (test["s1"][:2,7:13]-test["s1"][2:3,7:13]).abs().max().item()
        report(overlap_velocity_delta=speed_delta)
        check(speed_delta<.001,"inter-environment contact")
    e.reset(states=air)
    limit = run(torch.full_like(zero,2.),time_limit=1)
    check(limit["timeout"].all() and limit["clipped"].any() and
          limit["pd_ratio"].abs().max()>1 and not limit["clip_end"].any(),"limit diagnostic")
    report(clamped_axes=int(limit["clipped"][0].sum()),peak_pd_ratio=limit["pd_ratio"].abs().max().item())
    # Force a height termination in free flight via the diagnostic threshold.
    e.reset(states=air)
    end = run(zero,min_height=air[0,2]-.001)
    terminal = end["s1"].clone()
    e.reset()
    check(end["term"].all() and not end["timeout"].any() and torch.equal(end["s1"],terminal)
          and not torch.equal(e.state(),terminal),"termination overwrite")
    arrays = {k:torch.stack([t[k] for t in traces]).cpu().numpy() for k in traces[0]}
    np.savez_compressed(dest/"transitions.npz",**arrays)
    report(transitions=len(traces)*e.count)
    (dest/"measurements.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    check(max(errors.values())<.001 and mass_err<1e-5,"physical parameters")
    check(metrics["min_response"]>0,"joint sign")
    check(max(metrics["fk_max"]+metrics["moving_fk"]+metrics["stand_fk"])<.001,"FK mismatch")
    check(metrics["reset_error"]<1e-5 and elapsed==240 and abs(metrics["dt"]-1/120)<1e-8,"reset or timing")
    check(metrics["stand_min_z"]>.89 and metrics["stand_max_xy"]<.05 and (loads>100).all()
          and ((loads.sum(1)-e.data["mass"]*9.81).abs()<30).all(),"stand")
    check((loads_drop[0]==0).all() and (loads_drop.amax((0,2))>550).all()
          and (falls[-1]["s1"][:,2]>.85).all(),"drop")
    for i,load in enumerate(supports):
        check((load[:,i].abs()<1).all() and (load[:,1-i]>100).all(),"support")
    check(metrics["foot_collision_N"][0]>1 and not any(metrics["foot_collision_N"][1:]),"foot pair")
    return metrics
