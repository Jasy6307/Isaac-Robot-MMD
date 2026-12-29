"""Local double-support curriculum. All evaluation uses a reloaded policy."""
import json
import html
import time
from hashlib import sha256
from pathlib import Path
import torch
import yaml
from .spec import BASE
from .c_models import Actor, World, critic, train_world, prediction, improve, fit_linear
from .c_reference import reference, seed_target
from .c_checks import evaluate


def signature():
    files = ["configs/anon_v4.json","configs/h1.yaml","src/physx_env.py","src/c_models.py",
             "src/c_reference.py","src/spec.py","src/c_checks.py","src/kinematics.py"]
    return {p:sha256((BASE/p).read_bytes()).hexdigest() for p in files}


@torch.no_grad()
def collect(env,ref):
    init = env.initial.clone()
    init[:,13:44] = ref[0,18:49]
    env.reset(states=init)
    rows = []
    for frame in ref[1:]:
        r = frame.expand(env.count,-1)
        s = env.state()
        expert = seed_target(s,r)
        noise = torch.randn_like(expert)*.006
        noise[:,[9,10,22,23]] *= .4
        step = env.step((expert+noise)/env.scale,end_frame=len(ref)-1,min_height=.72)
        if step["term"].any():
            raise RuntimeError("Bootstrap failed at step "+str(len(rows)))
        rows.append(dict(s=s,target=step["target"],expert=expert,s1=step["s1"],ref=r,
                         contact=step["contact"]))
    return {k:torch.stack([row[k] for row in rows]) for k in rows[0]}


@torch.no_grad()
def refine_arms(actor,data):
    # Regress systematic arm errors on the commanded reference only. Do not
    # alter the balance gains, physics samples or any held-out trajectory.
    features,errors = [],[]
    for d in data:
        ref = d["ref"].flatten(0,1)
        x = actor.features(d["s"].flatten(0,1),ref)
        features.append(x[:,:64])
        errors.append(ref[:,18:49]-d["s1"].flatten(0,1)[:,13:44])
    correction = torch.nn.Linear(64,31,device=ref.device)
    fit_linear(correction,torch.cat(features),torch.cat(errors),.2)
    for sl in (slice(11,18),slice(24,31)):
        actor.projection.weight[sl,:64] += .9*correction.weight[sl]
        actor.projection.bias[sl] += .9*correction.bias[sl]


def run(args,dest,env_type):
    start = time.monotonic()
    events = []
    def log(event,**stats):
        obj = dict(time=time.strftime("%H:%M:%S"),seconds=round(time.monotonic()-start,2),
                   event=event,**stats)
        print("H1_C",json.dumps(obj,ensure_ascii=False,allow_nan=False),flush=True)
        events.append(obj)
        with (dest/"progress.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(obj)+"\n")
        page = """<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=10>
        <title>H1 · PhysX</title><style>body{max-width:960px;margin:40px auto;background:#101824;color:#e6edf8;font:17px system-ui}
        article{border-left:3px solid #52d9b3;padding:6px 18px;margin:14px;background:#1b2939}
        pre{white-space:pre-wrap;color:#b3d9ff}</style><h1>Anon H1 · GPU PhysX · 120 / 30 Hz</h1>"""
        for item in reversed(events):
            label = html.escape(item["time"]+" · "+item["event"])
            details = html.escape(json.dumps({k:v for k,v in item.items() if k not in ("time","event")},indent=2))
            page += f"<article>{label}<pre>{details}</pre></article>"
        (dest/"dashboard.html").write_text(page,encoding="utf8")
    log("初始化",mode=args.mode,checkpoint=str(args.checkpoint),refine_arms=args.refine_arms)
    cfg = yaml.safe_load((BASE/"configs/h1.yaml").read_text(encoding="utf8"))
    env = env_type(4 if args.mode=="train" else 3)
    torch.manual_seed(42)
    device = env.device
    actor,world,value = Actor().to(device),World().to(device),critic().to(device)
    refs = [reference(i,device) for i in range(3)]
    for i,r in enumerate(refs):
        if not ((r[:,18:49]>=env.limits[:,0]) & (r[:,18:49]<=env.limits[:,1])).all():
            raise RuntimeError("Reference exceeds limits")
        torch.save(r.cpu(),dest/f"L{i}_reference.pt")
    train,valid = [],[]
    first = 0
    if args.checkpoint:
        cp = torch.load(args.checkpoint,map_location=device,weights_only=True)
        if cp["signature"]!=signature():
            raise ValueError("Model or physics signature changed")
        for model,key in ((actor,"actor"),(world,"world"),(value,"value")):
            model.load_state_dict(cp[key])
        first = cp["level"]+1
        if args.mode=="train":
            train,valid = cp["train"],cp["valid"]
            torch.set_rng_state(cp["cpu_rng"].cpu())
            torch.cuda.set_rng_state(cp["gpu_rng"].cpu())
    if args.mode=="eval" and not args.checkpoint:
        raise ValueError("Need a frozen checkpoint")
    if args.mode=="train" and first>=3:
        raise ValueError("Curriculum already complete")
    results = {}
    for level in range(first,3) if args.mode=="train" else [first-1]:
        if args.mode=="train":
            log(f"L{level} · PhysX 采样",steps=len(refs[level])-1)
            d = collect(env,refs[level])
            train.append({k:v[:,:3].contiguous() for k,v in d.items()})
            valid.append({k:v[:,3:].contiguous() for k,v in d.items()})
            actor.initialize(train)
            if args.refine_arms:
                refine_arms(actor,train)
            log(f"L{level} · 世界模型拟合",samples=sum(len(x["s"])*3 for x in train))
            loss = train_world(world,train,240,cfg["wm_window"])
            tests = [prediction(world,x) for x in valid]
            log(f"L{level} · 留出轨迹预测",loss=loss,tests=tests)
            if any(test[20]["q_deg"]>=test[20]["cv_deg"] for test in tests):
                raise RuntimeError("20-step prediction failed to beat constant velocity")
            for block in range(3):
                losses = improve(actor,value,world,train,env.limits,cfg,20)
                log(f"L{level} · 策略与价值更新",updates=(block+1)*20,**losses)
            cp = dict(signature=signature(),level=level,refine_arms=args.refine_arms,
                      actor=actor.state_dict(),world=world.state_dict(),
                      value=value.state_dict(),train=train,valid=valid,config=cfg,
                      cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
            checkpoint = dest/f"L{level}.pt"
            torch.save(cp,checkpoint)
        else:
            checkpoint = args.checkpoint
        policy = Actor().to(device)
        policy.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)["actor"])
        policy.eval().requires_grad_(False)
        log(f"L{level} · 冻结权重复测",sha256=sha256(checkpoint.read_bytes()).hexdigest())
        for test in reversed(range(level+1)):
            path = dest/f"policy{level}_L{test}.pt"
            metrics = evaluate(env,policy,refs[test],test,path)
            results[path.stem] = metrics
            log(f"L{level} 权重 · L{test} 验收",**metrics)
            (dest/"validation.json").write_text(json.dumps(results,indent=2),encoding="utf8")
            if not metrics["passed"]:
                raise RuntimeError(f"L{test} evaluation failed")
    log("完成",passed=True,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
    (dest/"result.json").write_text(json.dumps(dict(passed=True,checks=results,events=events),indent=2),encoding="utf8")
