"""Incremental L3-L5 training with retained L2 weights and real PhysX gates."""
import html
import json
import time
from hashlib import sha256
import torch
import yaml
from .spec import BASE
from .curriculum import signature
from .c_models import World,critic,train_world,prediction,improve
from .lower_policy import ExtendedActor
from .lower import reference,demo
from .lower_validation import evaluate


def version():
    return {**signature(),**{n:sha256((BASE/n).read_bytes()).hexdigest() for n in
            ("src/lower_policy.py","src/lower.py")}}


@torch.no_grad()
def collect(e,ref,level):
    init = e.initial.clone()
    init[:,13:44] = ref[0,18:49]
    e.reset(states=init)
    params = ref.new_tensor([2.5,.35 if level!=5 else .36,0.,.025 if level==5 else 0.]).expand(e.count,4)
    rows = []
    for i,frame in enumerate(ref[1:]):
        r = frame.expand(e.count,-1)
        s = e.state()
        expert = demo(s,r,params)
        noise = torch.randn_like(expert)*.004
        noise[:,5:11] *= .18
        noise[:,18:24] *= .18
        t = e.step((expert+noise)/e.scale,end_frame=len(ref)-1,min_height=.70)
        if t["term"].any():
            raise RuntimeError(f"L{level} collection failed at {i} {s[:,:3]}")
        rows.append(dict(s=s,target=t["target"],expert=expert,s1=t["s1"],ref=r,contact=t["contact"]))
    return {k:torch.stack([x[k] for x in rows]) for k in rows[0]}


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

    log("初始化",mode=args.mode,checkpoint=str(args.checkpoint))
    cfg = yaml.safe_load((BASE/"configs/h1.yaml").read_text(encoding="utf8"))
    e = env_type(4 if args.mode=="train" else 3)
    torch.manual_seed(42)
    dev = e.device
    actor,wm,value = ExtendedActor().to(dev),World().to(dev),critic().to(dev)
    refs = [reference(i,dev) for i in range(6)]
    for i,r in enumerate(refs):
        if not ((r[:,18:49]>=e.limits[:,0]) & (r[:,18:49]<=e.limits[:,1])).all():
            raise ValueError("Reference exceeds limits")
        torch.save(r.cpu(),dest/f"L{i}_reference.pt")
    cp = torch.load(args.checkpoint,map_location=dev,weights_only=True)
    first = cp["level"]+1
    if cp["signature"]!=(signature() if first==3 else version()):
        raise ValueError("Incompatible checkpoint")
    if first==3:
        actor.upper.load_state_dict(cp["actor"])
        train,valid = [],[]
    else:
        actor.load_state_dict(cp["actor"])
        train,valid = cp["train"],cp["valid"]
    wm.load_state_dict(cp["world"])
    value.load_state_dict(cp["value"])
    torch.set_rng_state(cp["cpu_rng"].cpu())
    torch.cuda.set_rng_state(cp["gpu_rng"].cpu())
    if args.mode=="train" and first>5:
        raise ValueError("Training already complete")
    results = {}
    for level in range(first,6) if args.mode=="train" else [first-1]:
        checkpoint = args.checkpoint
        if args.mode=="train":
            log(f"L{level} · PhysX 采样",steps=len(refs[level])-1)
            d = collect(e,refs[level],level)
            train.append({k:v[:,:3].contiguous() for k,v in d.items()})
            valid.append({k:v[:,3:].contiguous() for k,v in d.items()})
            actor.initialize(train)
            log(f"L{level} · 世界模型拟合",samples=sum(len(x["s"])*3 for x in train))
            loss = train_world(wm,train,300,cfg["wm_window"])
            tests = [prediction(wm,x) for x in valid]
            log(f"L{level} · 留出预测",loss=loss,tests=tests)
            if any(test[20]["q_deg"]>=test[20]["cv_deg"] for test in tests):
                raise RuntimeError("20-step prediction failed to beat constant velocity")
            for block in range(3):
                losses = improve(actor,value,wm,train,e.limits,cfg,20)
                log(f"L{level} · 策略与价值更新",updates=20*(block+1),**losses)
            checkpoint = dest/f"L{level}.pt"
            torch.save(dict(signature=version(),level=level,actor=actor.state_dict(),world=wm.state_dict(),
                            value=value.state_dict(),train=train,valid=valid,config=cfg,
                            cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),checkpoint)
        policy = ExtendedActor().to(dev)
        policy.load_state_dict(torch.load(checkpoint,map_location=dev,weights_only=True)["actor"])
        policy.eval().requires_grad_(False)
        log(f"L{level} · 冻结复测",sha256=sha256(checkpoint.read_bytes()).hexdigest())
        for test in reversed(range(0 if level==5 or args.mode=="eval" else 3,level+1)):
            path = dest/f"policy{level}_L{test}.pt"
            metrics = evaluate(e,policy,refs[test],test,path)
            results[path.stem] = metrics
            log(f"L{level} 权重 · L{test} 验收",**metrics)
            (dest/"validation.json").write_text(json.dumps(results,indent=2),encoding="utf8")
            if not metrics["passed"]:
                raise RuntimeError(f"L{test} evaluation failed")
    log("完成",passed=True)
    (dest/"result.json").write_text(json.dumps(dict(passed=True,checks=results,events=events),indent=2),encoding="utf8")
