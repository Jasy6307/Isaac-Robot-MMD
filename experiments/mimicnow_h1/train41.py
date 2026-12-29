"""U4.1 PPO, shared full motion feedback, GPU PhysX 120/30 Hz."""
from pathlib import Path
import os, time, argparse, traceback, json
from src.d20_monitor import write
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
p=argparse.ArgumentParser()
p.add_argument('run')
p.add_argument('--warm',action='store_true')
p.add_argument('--start')
p.add_argument('--n',type=int,default=4096)
p.add_argument('--rounds',type=int,default=360)
p.add_argument('--check',type=int,default=60)
p.add_argument('--seed',type=int,default=4141)
p.add_argument('--sd',type=float,default=.42)
p.add_argument('--end',type=float,default=.205)
p.add_argument('--focus',action='store_true',help='Prioritise failed tracks and improve final stability')
args=p.parse_args()
assert args.run.isidentifier()
out=root/args.run
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
events=[]
begin=time.monotonic()
def report(msg):
    line=f"{time.strftime('%H:%M:%S')}  {msg}"
    events.append(line)
    print(line,flush=True)
    write(out/'dashboard.html','''<!doctype html><html lang=zh><meta charset=utf-8><meta http-equiv=refresh content=8>
    <title>U4.1 · 爱音真人基础动作训练</title><style>body{background:#111a29;color:#e4eef9;margin:4% auto;width:90%;max-width:1150px;font:16px/1.8 "Microsoft Yahei",sans-serif}
    h1{color:#96e8cd}pre{font:15px/1.9 Consolas,monospace;white-space:pre-wrap}section{border-left:3px solid #90bdef;padding-left:20px}</style>
    <h1>ANON　/　U4.1　真人基础动作训练</h1><section>Isaac Sim　120 / 30 Hz　·　共享残差 PPO　·　'''+str(args.n)+' 并行　·　'+('16 条无警告参考' if args.warm else '30 条开发参考')+
    '　·　每 8 秒刷新<br>训练回报越高越好。定期整段检查仅用于选权重，最终以独立单环境复核为准。</section><pre>'+'\n'.join(events[::-1])+'</pre></html>')
report('准备 GPU 环境')
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def run():
    import numpy as np,torch
    from src.parallel_h1 import ParallelH1
    from src.motion_library import MotionLibrary,digest
    from src.u41 import table,obs,Actor,NA,mlp,errors
    from src.symmetry import Mirror
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    n=args.n
    horizon=24
    assert n%256==0
    folder=root/('U4refs' if args.warm else 'U41refs')
    meta=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    lib=MotionLibrary(folder/'library')
    keys=[k for k in sorted(meta) if not args.warm or not meta[k]['qa']['warnings']]
    m=len(keys)
    assert m==(16 if args.warm else 30) and all(k[0] in 'CS' for k in keys)
    refs=[lib.get(k)[0].copy() for k in keys]
    assert all(np.array_equal(x,np.load(folder/(k+'.npz'))['x']) for k,x in zip(keys,refs))
    e=ParallelH1(n)
    d=e.device
    mirror=Mirror(e.data)
    refs=refs+[mirror('reference',torch.tensor(x)).numpy() for x in refs]
    lengths=torch.tensor([len(x)-1 for x in refs],device=d)
    L=int(lengths.max())
    levels=torch.tensor(np.stack([np.pad(table(x),((0,L+1-len(x)),(0,0)),mode='edge') for x in refs]),device=d)
    nobs=levels.shape[-1]-155+75+NA
    cfg=dict(schema='u41.1',nobs=nobs,keys=keys,manifest=digest(folder/'manifest.json'),args=vars(args))
    write(out/'training.json',json.dumps(cfg,indent=2))
    actor=Actor(nobs).to(d)
    critic=mlp(nobs+4*args.focus,1).to(d)
    if args.start:
        cp=torch.load(root/args.start,weights_only=True,map_location=d)
        actor.load_state_dict(cp['model'])
        weights=cp['critic']
        if args.focus and weights['0.weight'].size(1)==nobs:
            weights['0.weight']=torch.nn.functional.pad(weights['0.weight'],(0,4))
        critic.load_state_dict(weights)
        cfg['parent_sha256']=digest(root/args.start)
        write(out/'training.json',json.dumps(cfg,indent=2))
    def privileged(x,remain):
        if not args.focus:return x
        aux=torch.stack((remain/60.,(60-remain).clamp_min(0)/30.,(30-remain).clamp_min(0)/15.,
                         (10-remain).clamp_min(0)*.4),-1)
        return torch.cat([x,aux],-1)
    lr=.00065 if not args.start else .00028
    pa=torch.optim.Adam(actor.parameters(),lr=lr,fused=True)
    pc=torch.optim.Adam(critic.parameters(),lr=.0015 if not args.start else .0008,fused=True)
    rows=torch.arange(n,device=d)
    priority=torch.ones(m,device=d)
    def advance(cmd):
        target=cmd.clamp(e.limits[:,0],e.limits[:,1])
        e.robot.set_dof_position_targets(target[:,e.write_order].contiguous(),e.ids)
        for _ in range(4):e.sim.step(render=False)
        return e.state()
    @torch.no_grad()
    def reset(ids,ratio):
        size=len(ids)
        k=(torch.multinomial(priority,size,replacement=True) if args.focus else torch.randint(m,(size,),device=d))
        k=k+(torch.rand(size,device=d)<(.22 if args.focus else .33)).long()*m
        start=(torch.rand(size,device=d)*(lengths[k]-12)).long()
        t=torch.where(torch.rand(size,device=d)<ratio,0,start)
        key[ids],idx[ids]=k,t
        prev[ids]=0.
        e.reset(ids=ids,states=levels[k,t,80:155])
    @torch.no_grad()
    def validate(step):
        # Repeat across different scene origins to reject brittle solutions.
        g=rows%m
        reps=n//m
        e.reset(states=levels[g,0,80:155])
        u=torch.zeros(n,NA,device=d)
        z=e.state()
        acc=torch.zeros(n,7,device=d)
        dead=torch.zeros(n,device=d,dtype=torch.bool)
        for i in range(1,L+1):
            a=levels[g,i-1]
            r=levels[g,i]
            cmd,u=actor.command(actor(obs(z,a,u)),u,r)
            z=advance(cmd)
            dx=(z[:,:2]-r[:,:2]).norm(dim=1)
            q=(z[:,13:44]-r[:,18:49]).abs().mean(1).rad2deg()
            v=z[:,7:9].norm(dim=1)
            ok=(i<=lengths[g])&~dead
            acc[:,0]+=ok
            acc[:,1]+=ok*dx
            acc[:,2]+=ok*q
            acc[:,3]+=ok*(i>lengths[g]-60)*v
            acc[:,4]+=ok*(i==lengths[g])*dx
            acc[:,5]+=ok*(dx>.30)
            acc[:,6]+=ok*(torch.exp(-60*dx.square())+torch.exp(-q*.12))
            dead|=(i<=lengths[g])&(z[:,2]<torch.minimum(r[:,2]-.20,torch.full_like(dx,.70)))
        complete=~dead
        passed=complete&(acc[:,1]/lengths[g]<=.15)&(acc[:,2]/lengths[g]<=10)&(acc[:,3]<=3)&(acc[:,4]<=.05)&(acc[:,5]<=lengths[g]*.05)
        def mean(a):return a[:reps*m].view(reps,m).float().mean(0).cpu().numpy()
        pm=mean(passed)
        done=mean(complete)
        steps=mean(acc[:,0])
        score=mean(acc[:,6]/lengths[g])
        diagnostics=[mean(x) for x in (acc[:,1]/lengths[g],acc[:,2]/lengths[g],acc[:,3]/60,acc[:,4])]
        info={k:dict(pass_rate=float(pm[i]),full=float(done[i]),steps=float(steps[i]),tracking=float(score[i]),
                     xy=float(diagnostics[0][i]),q=float(diagnostics[1][i]),
                     hold_mps=float(diagnostics[2][i]),end_xy=float(diagnostics[3][i])) for i,k in enumerate(keys)}
        if args.focus:
            priority.copy_(.30*priority+.70*torch.as_tensor(1+2.5*(1-pm)+.75*(1-done),device=d))
        write(out/f'check{step:04}.json',json.dumps(info,indent=2))
        metric=float(pm.sum()+.20*done.sum()+.12*score.sum())
        report(f"第 {step} 轮整段检查　平均通过 {pm.sum():.2f}/{m}　跑满 {done.sum():.2f}　平均 {steps.mean():.1f} 步　评分 {metric:.3f}")
        return metric
    key=torch.zeros(n,dtype=torch.long,device=d)
    idx=key.clone()
    prev=torch.zeros(n,NA,device=d)
    reset(rows,.20)
    best=-1
    report(f"开始　{m} 条原动作和镜像　{n} 环境　每轮 {horizon} 步　{args.rounds} 轮")
    for it in range(1,args.rounds+1):
        frac=it/args.rounds
        sd=args.sd+(args.end-args.sd)*frac
        ratio=.18+.37*frac
        with torch.no_grad():
            batch=[]
            for i in range(horizon):
                z=e.state()
                r=levels[key,idx]
                x=obs(z,r,prev)
                mu=actor(x)
                critic_x=privileged(x,lengths[key]-idx)
                val=critic(critic_x).flatten()
                noise=torch.randn_like(mu)
                act=mu+noise*sd
                idx+=1
                nxt=levels[key,idx]
                cmd,u=actor.command(act,prev,nxt)
                z=advance(cmd)
                err,tilt=errors(z,nxt)
                pos=err[:,0].square().sum(1)
                vel=err[:,1].square().sum(1)
                rot=tilt.square().sum(1)
                av=err[:,2].square().sum(1)
                j=(z[:,13:44]-nxt[:,18:49]).square().mean(1)
                jv=(z[:,44:]-nxt[:,49:80]).square().mean(1)
                hold=idx>lengths[key]-60
                reward=(.30*torch.exp(-64*pos)+.16*torch.exp(-2.0*vel)+.16*torch.exp(-10*rot)
                       +.14*torch.exp(-46*j)+.06*torch.exp(-.20*av)+.04*torch.exp(-.4*jv)+.10
                       +hold*(.27*torch.exp(-110*vel)+.18*torch.exp(-520*pos))
                       -.042*(u-prev).square().mean(1)-.024*u.square().mean(1))
                term=(pos>.48**2)|(rot>1.2)|(err[:,0,2]<-.21)
                end=idx>=lengths[key]
                reset_mask=term|end
                reward+=end.float()*(~term)*2-term.float()*2
                if args.focus:
                    reward+=.15*torch.exp(-150*pos)+.09*torch.exp(-7*vel)
                    reward+=hold*(.27*torch.exp(-230*vel)+.30*torch.exp(-950*err[:,0,:2].square().sum(1)))
                    reward+=end*(~term)*3.*torch.exp(-420*err[:,0,:2].square().sum(1))
                batch.append((critic_x,act,mu,val,reward,reset_mask))
                prev=u
                ids=reset_mask.nonzero().flatten()
                if len(ids):reset(ids,ratio)
            ret=critic(privileged(obs(e.state(),levels[key,idx],prev),lengths[key]-idx)).flatten()
            advantage=0.
            advs=[]
            for _,_,_,v,rew,stop in reversed(batch):
                advantage=rew-v+.978*(~stop)*(ret+.945*advantage)
                ret=v
                advs.append(advantage)
            adv=torch.cat(advs[::-1])
            X,A,M,V,W,D=[torch.cat(q) for q in zip(*batch)]
            returns=adv+V
            adv=(adv-adv.mean())/(adv.std()+1.e-6)
        kl=[]
        for epoch in range(4):
            for ids in torch.randperm(len(X),device=d).chunk(6):
                x=X[ids]
                m2=actor(x[:,:nobs])
                diff=m2-M[ids]
                k=diff.square().sum(-1)*(.5/(sd*sd))
                logratio=((A[ids]-M[ids])*diff).sum(-1)/(sd*sd)-k
                ratio1=logratio.clamp(-16,10).exp()
                a=adv[ids]
                loss=-torch.minimum(ratio1*a,ratio1.clamp(.8,1.2)*a).mean()
                loss+=.0015*m2.square().mean()
                pa.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
                pa.step()
                pred=critic(x).flatten()
                value_loss=(pred-returns[ids]).square().mean()
                pc.zero_grad(set_to_none=True)
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(),2.)
                pc.step()
                kl.append(k.detach().mean())
        mean_kl=float(torch.stack(kl).mean())
        if mean_kl>.025:lr=max(.000015,lr/1.45)
        elif mean_kl<.010:lr=min(.0018,lr*1.25)
        pa.param_groups[0]['lr']=lr
        if not np.isfinite(mean_kl):raise ValueError('Non-finite PPO update')
        if it==1 or it%5==0:
            elapsed=time.monotonic()-begin
            report(f"第 {it:4}/{args.rounds} 轮　回报 {float(W.mean()):.4f}　重置 {int(D.sum()):5}　KL {mean_kl:.4f}　学习率 {lr:.6f}　{int(elapsed)} s")
        if it%args.check==0 or it==args.rounds:
            metric=validate(it)
            file=out/f'policy{it:04}.pt'
            torch.save(dict(**cfg,step=it,model=actor.state_dict(),critic=critic.state_dict(),metric=metric),file)
            if metric>best:
                best=metric
                write(out/'best.json',json.dumps(dict(path=file.name,metric=metric)))
            reset(rows,ratio)
    report('训练完成')
code=1
try:
    run()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
