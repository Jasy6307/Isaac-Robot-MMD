"""Local CEM feedback correction, retaining the frozen base and all passing anchors."""
from pathlib import Path
import os,json,traceback,argparse,time
from src.d20_monitor import write
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
ap=argparse.ArgumentParser()
ap.add_argument('--base',required=True)
ap.add_argument('--run',required=True)
ap.add_argument('keys',nargs='+')
args=ap.parse_args()
assert args.base.isidentifier() and args.run.isidentifier()
out=root/args.run
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
events=[]
def report(*fields):
    events.append(time.strftime('%T')+' '+' '.join(map(str,fields)))
    print(events[-1],flush=True)
    write(out/'dashboard.html','<meta charset=utf-8><meta http-equiv=refresh content=10><h1>U2 · 局部增益训练</h1><pre>'+'\n'.join(events)+'</pre>')
report('初始化')
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def train():
    import torch
    from src.parallel_h1 import ParallelH1
    from src.u2 import U2,features,basis
    from src.support import action,SIGMA,LANDING_SIGMA
    from src.motion_library import MotionLibrary,geometry,digest
    from src.spec import convert
    torch.set_num_threads(2)
    torch.manual_seed(804)
    torch.set_float32_matmul_precision('highest')
    n=2048
    e=ParallelH1(n)
    dev=e.device
    path=root/args.base/'U2.pt'
    net=U2(path,dev)
    cp=torch.load(path,weights_only=True,map_location='cpu')
    deltas=cp.get('adjust',torch.zeros(2,len(net.centers),32,dtype=torch.double))
    links=[e.links.index(k+'_ankle_roll') for k in ('left','right')]
    for key in args.keys:
        lib=MotionLibrary(root/('stage_d_m01/library' if key.startswith('M') else 'U1_holdout_v1/library'))
        meta=lib.clips[key]
        x,c=lib.get(key)
        ref=torch.tensor(x,device=dev)
        expected=torch.tensor(c,device=dev)
        ankles=torch.tensor(geometry(x)[0],device=dev,dtype=torch.float32)
        net.bind(ref,e.frame)
        mirror=net.flip
        r=net.mirror('reference',ref) if mirror else ref
        phi=basis(features(r),net.centers)
        anchor=int(phi.argmax())
        assert net.mix and torch.allclose(features(r),net.centers[anchor],atol=1e-6)
        raw=(phi@net.weights)[:32]
        init=e.initial.clone()
        init[:,13:44]=ref[0,18:49]
        mean=(raw+deltas[int(mirror),anchor]).float().to(dev)
        std=mean.new_tensor(SIGMA+LANDING_SIGMA)
        end=len(x)-1
        swing={t:ev['foot'] for ev in meta['events'] for t in range(ev['start']+1,ev['end']+1)}
        land={t for ev in meta['events'] for t in range(ev['end']+3,ev['end']+7)}
        best=None
        for epoch in range(6):
            scale=std*torch.logspace(-3,-.45,n,device=dev)[:,None] if epoch==0 else width
            p=mean+torch.randn(n,32,device=dev)*scale
            p[0]=mean
            e.reset(states=init)
            alive=torch.ones(n,dtype=torch.bool,device=dev)
            cost=mean.new_zeros(n)
            for t in range(1,end+1):
                s=e.state()
                z=net.mirror('state',s) if mirror else s
                a=action(net.net,z,r[t].expand(n,-1),r[min(t+6,end)].expand(n,-1),p)
                if mirror:a=net.mirror('action',a)
                tr=e.advance(s,(a/e.scale)*e.scale,end)
                z=tr['s1']
                alive &= ~tr['term']
                hit=tr['contact'].mean(1)>5
                err=(z[:,:3]-ref[t,:3]).square().sum(-1)
                cost+=torch.where(alive,(err*160+.12*z[:,7:10].square().sum(-1)).clamp_max(10),40.)
                cost+=1.5*(hit!=expected[t]).float().sum(-1)+100*(~hit.any(1)).float()
                if t in swing:cost+=100*(~hit[:,1-swing[t]]).float()
                if t in land or t>end-60:
                    cost+=60*(~hit.all(1)).float()+z[:,7:9].norm(dim=-1)*3
                if t in land or t==end:
                    feet=convert(e.robot.get_link_transforms()[:,links,:3]-e.origins[:,None])
                    miss=(feet-ankles[t]).norm(dim=-1).amax(-1)
                    cost+=1000*(miss-.015).clamp(0,.2)
                if t%90==0 and not alive.any():break
            cost+=(~alive).float()*10000
            rank=cost.nan_to_num(nan=1e9).topk(48,largest=False)
            elite=p[rank.indices]
            mean=elite.mean(0)
            width=torch.maximum(elite.std(0)*.8,std*.002)
            report(key,epoch+1,'完整',int(alive.sum()),'代价',round(float(rank.values[0]),3))
            if best is None or float(rank.values[0])<best[0]:
                best=(float(rank.values[0]),elite.clone())
                torch.save(best[1].cpu(),out/(key+'.pt'))
            if best[0]<45 and int(alive.sum())>=20:break
        deltas[int(mirror),anchor]=best[1][0].cpu().double()-raw
        cp['adjust']=deltas
        torch.save(cp,out/'U2.pt')
        write(out/'train.json',json.dumps(dict(sha256=digest(out/'U2.pt'),base=digest(path),events=events),ensure_ascii=False,indent=2))
    report('完成')

code=1
try:
    import torch
    with torch.no_grad():train()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
