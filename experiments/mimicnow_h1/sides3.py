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
    write(out/'dashboard.html','<meta charset=utf-8><meta http-equiv=refresh content=10><h1>U3 · 局部增益训练</h1><pre>'+'\n'.join(events)+'</pre>')
report('初始化')
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def train():
    import torch
    from src.parallel_h1 import ParallelH1
    from src.u2 import U2,features,basis
    from src.support import SIGMA,LANDING_SIGMA
    from src.u3 import timing_action as action
    from src.motion_library import MotionLibrary,geometry,digest
    from src.spec import convert
    torch.set_num_threads(2)
    torch.manual_seed(804)
    torch.set_float32_matmul_precision('highest')
    batch=192
    n=batch*8
    e=ParallelH1(n)
    dev=e.device
    e.origins-=e.origins.mean(0)
    path=root/args.base/'U2.pt'
    net=U2(path,dev)
    cp=torch.load(path,weights_only=True,map_location='cpu')
    deltas=cp.get('adjust',torch.zeros(2,len(net.centers),32,dtype=torch.double))
    links=[e.links.index(k+'_ankle_roll') for k in ('left','right')]
    lib=MotionLibrary(root/'U3_train/library')
    for key in args.keys:
        start=1 if key=='hold' else 9
        ids=[f'R{i:02}' for i in range(start,start+8)]
        refs=[lib.get(k) for k in ids]
        end=max(len(x) for x,c in refs)-1
        def pad(y):
            a=torch.tensor(y,device=dev)
            return torch.cat([a,a[-1:].expand(end+1-len(a),*a.shape[1:])])
        ref=torch.stack([pad(x) for x,c in refs],1)
        expected=torch.stack([pad(c) for x,c in refs],1)
        ankles=torch.stack([pad(geometry(x)[0]).float() for x,c in refs],1)
        row=torch.arange(n,device=dev)//batch
        flip=(row>=4)[:,None]
        canonical=ref.clone()
        for j in range(4,8):canonical[:,j]=net.mirror('reference',ref[:,j])
        x=torch.tensor(refs[1][0],device=dev)
        net.bind(x,e.frame)
        assert net.mix and not net.flip
        phi=basis(features(x),net.centers)
        raw=phi@net.weights
        mean=(raw[:32]+deltas[:,phi.argmax()]).float().to(dev)[:,None,:]
        std=mean.new_tensor(SIGMA+LANDING_SIGMA)
        init=e.initial.clone()
        init[:,13:44]=ref[0,row,18:49]
        landing=torch.zeros(end+1,8,device=dev,dtype=torch.bool)
        recovery=landing.clone()
        for j,k in enumerate(ids):
            for ev in lib.clips[k]['events']:
                landing[ev['end']+3:ev['end']+7,j]=True
            recovery[len(refs[j][0])-60:,j]=True
        land={ev['end']+4 for k in ids for ev in lib.clips[k]['events']}
        best=[1e20,1e20]
        # Vary stabilizing feedback without disturbing feedforward swing offsets too much.
        std=std*.04
        std[[3,4,5,6,7,8,9,10,31]]=std.new_tensor([.8,.14,.7,.16,.65,.6,.16,.14,.018])
        mean=torch.cat((mean,mean.new_tensor([1.,.25,0.,0.,1.,.25,0.,0.]).view(1,1,8).expand(2,1,-1)),2)
        std=torch.cat((std*.5,std.new_tensor([1.1,.25,.006,.4,1.1,.25,.006,.4])))
        for epoch in range(22):
            scale=std if not epoch else width
            sample=mean+torch.randn(2,batch,40,device=dev)*scale
            sample[:,0]=mean[:,0]
            p=sample[:,None].expand(-1,4,-1,-1).reshape(n,40)
            e.reset(states=init)
            alive=torch.ones(n,dtype=torch.bool,device=dev)
            cost=mean.new_zeros(n)
            for t in range(1,end+1):
                s=e.state()
                z=torch.where(flip,net.mirror('state',s),s)
                a=action(net.net,z,canonical[t,row],canonical[min(t+6,end),row],p)
                a=torch.where(flip,net.mirror('action',a),a)
                tr=e.advance(s,(a/e.scale)*e.scale,end)
                z=tr['s1']
                alive &= ~tr['term']
                hit=tr['contact'].mean(1)>5
                err=(z[:,:3]-ref[t,row,:3]).square().sum(-1)
                # Catch accumulated stance drift before termination.
                vel=(z[:,7:9]-ref[t,row,12:14]).square().sum(-1)
                cost+=torch.where(alive,(err*500+vel*8+z[:,4:6].square().sum(-1)*60).clamp_max(20),40.)
                cost+=2*(hit!=expected[t,row]).float().sum(-1)+100*(~hit.any(1)).float()
                mask=landing[t,row]|recovery[t,row]
                cost+=mask*(60*(~hit.all(1)).float()+z[:,7:9].norm(dim=-1)*4)
                if t==end or t in land:
                    feet=convert(e.robot.get_link_transforms()[:,links,:3]-e.origins[:,None])
                    miss=(feet-ankles[t,row]).norm(dim=-1).amax(-1)
                    cost+=(landing[t,row]|(t==end))*2000*(miss-.012).clamp(0,.2)
            cost=(cost+(~alive).float()*500).nan_to_num(nan=1e9).view(8,batch)
            cost=cost.view(2,4,batch)
            rank=(cost.mean(1)*.7+cost.amax(1)*.3).topk(10,largest=False)
            elite=sample.gather(1,rank.indices[:,:,None].expand(-1,-1,40))
            mean=.8*elite.mean(1,keepdim=True)+.2*elite[:,:1]
            width=torch.maximum(elite.std(1,keepdim=True)*.9,std*.014)
            ok=alive.view(2,4,batch).all(1).sum(1).tolist()
            val=rank.values[:,0].tolist()
            report(key,epoch+1,'四项',ok,'代价',[round(x,1) for x in val],alive.view(8,batch).sum(1).tolist())
            for j in range(2):
                if val[j]<best[j]:
                    best[j]=val[j]
                    torch.save((elite[j].cpu().clone(),raw[32:]),out/(key+str(j)+'.pt'))
            if min(ok)>30 and max(best)<140:break
    report('完成')
code=1
try:
    import torch
    with torch.no_grad():train()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
