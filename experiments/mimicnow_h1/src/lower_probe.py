import torch
from .lower import reference,demo
from .spec import convert


@torch.no_grad()
def probe(e,dest):
    idx = [e.links.index(s+"_ankle_roll") for s in ("left","right")]
    for level in (5,):
        ref = reference(level,e.device)
        rows = [[2.5,a,0.,h] for a in (.30,.36,.42) for h in (0.,.025,.05,.075)]
        params = ref.new_tensor(rows)
        init = e.initial.clone()
        init[:,13:44] = ref[0,18:49]
        e.reset(states=init)
        out = []
        for r in ref[1:]:
            rr=r.expand(e.count,-1)
            q = demo(e.state(),rr,params)
            t = e.step(q/e.scale,min_height=-100)
            feet = convert(e.robot.get_link_transforms()[:,idx,:3]-e.origins[:,None])
            out.append(torch.cat([t["s1"],feet.flatten(1),t["contact"][...,2].mean(1)],1))
        z = torch.stack(out).cpu()
        torch.save((params.cpu(),z),dest/f"L{level}.pt")
        print("LEVEL",level,"minZ",z[:,:,2].amin(0).numpy().round(3),"maxXY",z[:,:,:2].abs().amax(0).numpy().round(3),
              "lift",z[:,:,[77,80]].amax(0).numpy().round(3),flush=True)
