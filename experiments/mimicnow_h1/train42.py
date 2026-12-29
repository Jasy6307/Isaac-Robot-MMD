"""U4.2 PPO, shared full motion feedback, GPU PhysX 120/30 Hz."""
from pathlib import Path
import os, time, argparse, traceback, json
from src.d20_monitor import write
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
p=argparse.ArgumentParser()
p.add_argument('run')
p.add_argument('--start',default='U41d/policy0540.pt')
p.add_argument('--refs',choices=['U42refs','U42smooth'],default='U42refs')
p.add_argument('--strength',type=float,default=1.)
p.add_argument('--recover',action='store_true',help='Replay hard balance intervals with extra start coverage')
p.add_argument('--timing',action='store_true',help='Refine swing height trajectories at original timing')
p.add_argument('--balance',action='store_true',help='Give unstable full rollouts priority, including late recovery')
p.add_argument('--n',type=int,default=4096)
p.add_argument('--rounds',type=int,default=480)
p.add_argument('--check',type=int,default=60)
p.add_argument('--seed',type=int,default=4242)
p.add_argument('--sd',type=float,default=.155)
p.add_argument('--end',type=float,default=.065)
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
    <title>U4.2 · 爱音真人基础动作训练</title><style>body{background:#111a29;color:#e4eef9;margin:4% auto;width:90%;max-width:1150px;font:16px/1.8 "Microsoft Yahei",sans-serif}
    h1{color:#96e8cd}pre{font:15px/1.9 Consolas,monospace;white-space:pre-wrap}section{border-left:3px solid #90bdef;padding-left:20px}</style>
    <h1>ANON　/　U4.2　真人基础动作训练</h1><section>Isaac Sim　120 / 30 Hz　·　共享残差 PPO　·　'''+str(args.n)+' 并行　·　'+'42 条开发参考 · 足底与制动'+
    '　·　每 8 秒刷新<br>训练回报越高越好。定期整段检查仅用于选权重，最终以独立单环境复核为准。</section><pre>'+'\n'.join(events[::-1])+'</pre></html>')
report('准备 GPU 环境')
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def run():
    import numpy as np,torch
    from src.parallel_h1 import ParallelH1
    from src.motion_library import MotionLibrary,digest
    from src.u41 import obs,Actor,NA,mlp,errors
    from src.u42 import prepare,FootSensors,signals,foot_reward
    from src.symmetry import Mirror
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    n=args.n
    horizon=24
    assert n%256==0
    folder=root/args.refs
    meta=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    lib=MotionLibrary(folder/'library')
    keys=list(meta)
    m=len(keys)
    assert set(keys)=={prefix+f'{i:02}' for prefix in 'CSDN' for i in range(1,16 if prefix in 'CS' else 7)}
    assert all(not life['qa']['warnings'] for life in meta.values())
    refs=[lib.get(k)[0].copy() for k in keys]
    assert all(np.array_equal(x,np.load(folder/(k+'.npz'))['x']) for k,x in zip(keys,refs))
    e=ParallelH1(n)
    sensors=FootSensors(e)
    d=e.device
    mirror=Mirror(e.data)
    refs=refs+[mirror('reference',torch.tensor(x)).numpy() for x in refs]
    lengths=torch.tensor([len(x)-1 for x in refs],device=d)
    L=int(lengths.max())
    data=[prepare(x) for x in refs]
    def make(j):
        arrays=[np.pad(v[j],[(0,L+1-len(v[j]))]+[(0,0)]*(v[j].ndim-1),mode='edge') for v in data]
        return torch.as_tensor(np.stack(arrays),device=d)
    levels,soles,brakes=map(make,range(3))
    nobs=levels.shape[-1]-155+75+NA
    cfg=dict(schema='u42.1',nobs=nobs,keys=keys,manifest=digest(folder/'manifest.json'),args=vars(args))
    write(out/'training.json',json.dumps(cfg,indent=2))
    actor=Actor(nobs).to(d)
    critic=mlp(nobs+4,1).to(d)
    cp=torch.load(root/args.start,weights_only=True,map_location=d)
    if cp['schema']=='u41.1':
        frozen=torch.load(root/'U41/U4.1.pt',map_location=d,weights_only=True)
        assert all(torch.equal(w,frozen['model'][k]) for k,w in cp['model'].items())
        pad=nobs-cp['nobs']
        cp['model']['net.0.weight']=torch.nn.functional.pad(cp['model']['net.0.weight'],(0,pad))
        wc=cp['critic']['0.weight']
        cp['critic']['0.weight']=torch.cat([wc[:,:-4],wc.new_zeros(len(wc),pad),wc[:,-4:]],1)
    else:
        assert cp['schema']=='u42.1'
        if cp['manifest']!=cfg['manifest']:
            assert args.refs=='U42smooth'
            assert cp['manifest']==digest(root/'U42refs/manifest.json')
            prior_meta=json.loads((root/'U42refs/manifest.json').read_text(encoding='utf8'))
            assert {k for k in keys if meta[k]['ref_hash']!=prior_meta[k]['ref_hash']}=={'D05'}
            assert all(meta['D05'][k]==prior_meta['D05'][k] for k in ('source','steps','start','input_hash'))
    actor.load_state_dict(cp['model'])
    critic.load_state_dict(cp['critic'])
    cfg['parent_sha256']=digest(root/args.start)
    write(out/'training.json',json.dumps(cfg,indent=2))
    def privileged(x,remain):
        aux=torch.stack((remain/60.,(60-remain).clamp_min(0)/30.,(30-remain).clamp_min(0)/15.,
                         (10-remain).clamp_min(0)*.4),-1)
        return torch.cat([x,aux],-1)
    lr=.00016
    pa=torch.optim.Adam(actor.parameters(),lr=lr,fused=True)
    pc=torch.optim.Adam(critic.parameters(),lr=.00065,fused=True)
    rows=torch.arange(n,device=d)
    dynamic=((soles[...,2].amin(-1)>.025).any(-1).float().sum(1)>6).float()[:m]
    prior=1.+dynamic*.85
    priority=prior.clone()
    hard=torch.zeros(m,device=d)
    failure_step=lengths[:m].float().clone()
    last=torch.zeros(n,2,4,3,device=d)
    near=torch.zeros(n,2,4,dtype=torch.bool,device=d)
    advance=sensors.advance
    @torch.no_grad()
    def reset(ids,ratio):
        size=len(ids)
        k=torch.multinomial(priority,size,replacement=True)
        k=k+(torch.rand(size,device=d)<.20).long()*m
        start=(torch.rand(size,device=d)*(lengths[k]-12)).long()
        t=torch.where(torch.rand(size,device=d)<ratio,0,start)
        if args.recover:
            early=(failure_step[k%m]-torch.rand(size,device=d)*42.-17.).long().clamp_min(0)
            t=torch.where(torch.rand(size,device=d)<.38*hard[k%m],early,t)
        if args.balance:
            t=torch.where(torch.rand(size,device=d)<(.88*hard[k%m]).clamp_max(.90),0,t)
        key[ids],idx[ids]=k,t
        prev[ids]=0.
        near[ids]=False
        e.reset(ids=ids,states=levels[k,t,80:155])
    @torch.no_grad()
    def validate(step):
        # Repeat across different scene origins to reject brittle solutions.
        g=rows%m
        reps=n//m
        e.reset(states=levels[g,0,80:155])
        u=torch.zeros(n,NA,device=d)
        z=e.state()
        acc=torch.zeros(n,13,device=d)
        if args.timing:abs_height=torch.zeros(n,device=d)
        before=torch.zeros_like(last)
        firm=torch.zeros_like(near)
        dead=torch.zeros(n,device=d,dtype=torch.bool)
        history=[]
        for i in range(1,L+1):
            a=levels[g,i-1]
            r=levels[g,i]
            cmd,u=actor.command(actor(obs(z,a,u)),u,r)
            z,foot,force=advance(cmd)
            dx=(z[:,:2]-r[:,:2]).norm(dim=1)
            q=(z[:,13:44]-r[:,18:49]).abs().mean(1).rad2deg()
            v=z[:,7:9].norm(dim=1)
            ok=(i<=lengths[g])&~dead
            h,h0,firm,mask,speed,swing,clear=signals(foot,force,soles[g,i],before,firm)
            before=foot
            active=ok&(i<=lengths[g]-60)
            bk=ok&brakes[g,i]
            acc[:,7]+=ok*(mask*speed).sum((1,2))
            acc[:,8]+=ok*mask.sum((1,2))
            acc[:,9]+=active*(clear&swing).sum(1)
            acc[:,10]+=active*swing.sum(1)
            if args.timing:abs_height+=active*((h-h0).abs()*swing).sum(1)
            acc[:,11]+=bk*(z[:,7:9]-r[:,12:14]).norm(dim=1)
            acc[:,12]+=bk
            acc[:,0]+=ok
            acc[:,1]+=ok*dx
            acc[:,2]+=ok*q
            acc[:,3]+=ok*(i>lengths[g]-60)*v
            acc[:,4]+=ok*(i==lengths[g])*dx
            acc[:,5]+=ok*(dx>.30)
            acc[:,6]+=ok*(torch.exp(-60*dx.square())+torch.exp(-q*.12))
            dead|=(i<=lengths[g])&(z[:,2]<torch.minimum(r[:,2]-.20,torch.full_like(dx,.70)))
            if args.recover:
                history.append(torch.cat([z[:m],h[:m],force[:m],dx[:m,None]],dim=1))
        complete=~dead
        passed=complete&(acc[:,1]/lengths[g]<=.15)&(acc[:,2]/lengths[g]<=10)&(acc[:,3]<=3)&(acc[:,4]<=.05)&(acc[:,5]<=lengths[g]*.05)
        def mean(a):return a[:reps*m].view(reps,m).float().mean(0).cpu().numpy()
        pm=mean(passed)
        done=mean(complete)
        steps=mean(acc[:,0])
        score=mean(acc[:,6]/lengths[g])
        diagnostics=[mean(x) for x in (acc[:,1]/lengths[g],acc[:,2]/lengths[g],acc[:,3]/60,acc[:,4])]
        slip=mean(acc[:,7]/acc[:,8].clamp_min(1))
        ns=mean(acc[:,10])
        nc=mean(acc[:,9])
        nb=mean(acc[:,12])
        brake=mean(acc[:,11])
        info={k:dict(pass_rate=float(pm[i]),full=float(done[i]),steps=float(steps[i]),tracking=float(score[i]),
                     xy=float(diagnostics[0][i]),q=float(diagnostics[1][i]),hold_mps=float(diagnostics[2][i]),
                     end_xy=float(diagnostics[3][i]),slip=float(slip[i]),swing=float(ns[i]),clear=float(nc[i]),
                     brake=float(brake[i]/max(1,nb[i])),brake_frames=float(nb[i])) for i,k in enumerate(keys)}
        problem=3.0*(1-pm)+.75*(1-done)+np.clip(slip*9.,0,1.5)+np.minimum(1,(ns-nc)/15.)
        if args.timing:
            mae=mean(abs_height/acc[:,10].clamp_min(1))
            for k,err in zip(keys,mae):info[k]['swing_mae_m']=float(err)
            miss=np.clip((ns-nc)/np.maximum(ns,8),0,1)
            problem+=np.clip(mae*80.,0.,6.)+miss*10.
        if args.recover:
            hard.copy_(torch.maximum(hard*.78,torch.as_tensor(1.-pm,device=d)))
            if args.balance:
                hard.copy_(torch.maximum(hard,torch.as_tensor((1.-pm)*8.,device=d).clamp_max(1.)))
            failure_step.copy_(torch.as_tensor(steps,device=d))
            problem+=17.*hard.cpu().numpy()+1.5*np.clip((ns-nc)/8.,0.,1.)
            problem+=4.*np.clip((ns-nc)/np.maximum(ns,8),0,1)
            np.save(out/f'state{step:04}.npy',torch.stack(history).cpu().numpy())
        priority.copy_(.25*priority+.75*(prior+torch.as_tensor(problem,device=d)))
        write(out/f'check{step:04}.json',json.dumps(info,indent=2,allow_nan=False))
        swing_rate=float(nc.sum()/max(1,ns.sum()))
        brake_err=float(brake.sum()/max(1,nb.sum()))
        metric=float(pm.sum()*3.0+.35*done.sum()+.10*score.sum()+10*swing_rate-62*slip.mean()-22*brake_err-50*diagnostics[2].mean())
        if args.timing:
            # Prefer stable completion, penalize large errors even for short swings.
            metric-=float(7.*(1.-pm).sum()+1.5*miss.sum()+9.*mae.sum())
        report(f"第 {step} 轮检查　通过 {pm.sum():.2f}/{m}　跑满 {done.sum():.2f}　滑速 {slip.mean()*100:.2f} cm/s　摆脚 {swing_rate:.1%}　制动误差 {brake_err*100:.2f} cm/s　评分 {metric:.3f}")
        return metric
    key=torch.zeros(n,dtype=torch.long,device=d)
    idx=key.clone()
    prev=torch.zeros(n,NA,device=d)
    initial_metric=validate(0)
    reset(rows,.20)
    best=-1
    if args.timing:
        best=initial_metric
        torch.save(dict(**cfg,step=0,model=actor.state_dict(),critic=critic.state_dict(),metric=best),out/'policy0000.pt')
        write(out/'best.json',json.dumps(dict(path='policy0000.pt',metric=best)))
    report(f"开始　{m} 条原动作和镜像　{n} 环境　每轮 {horizon} 步　{args.rounds} 轮")
    for it in range(1,args.rounds+1):
        frac=it/args.rounds
        sd=args.sd+(args.end-args.sd)*frac
        ratio=.18+.37*frac
        if args.recover:ratio=.40+.24*frac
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
                z,foot,force=advance(cmd)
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
                reward+=.15*torch.exp(-150*pos)+.09*torch.exp(-7*vel)
                reward+=hold*(.27*torch.exp(-230*vel)+.30*torch.exp(-950*err[:,0,:2].square().sum(1)))
                reward+=end*(~term)*3.*torch.exp(-420*err[:,0,:2].square().sum(1))
                brake=brakes[key,idx]
                dv=err[:,1,:2].norm(dim=1)
                loss,near=foot_reward(foot,force,soles[key,idx],last,near,dv,brake)
                last=foot
                entry=hold&(idx<=lengths[key]-51)
                weight=args.strength*min(1.,.55+it/180)
                reward+=weight*(.35-loss+.35*entry*torch.exp(-95*dv.square()))
                if args.recover:
                    # Reward dynamic stability around the transition into the held pose.
                    stopping=brake|entry|((idx<=lengths[key]-60)&(idx>=lengths[key]-68))
                    reward+=stopping*(.55*torch.exp(-60.*dv.square())+.25*torch.exp(-430.*pos))
                    reward+=.28*torch.exp(-130*pos-11*rot)+.12*torch.exp(-6*vel)
                    clearance=foot[...,2].amin(-1)
                    must_clear=soles[key,idx,...,2].amin(-1)>.030
                    reward-=.30*(must_clear*((.022-clearance)/.022).clamp(0,1)).sum(1)
                    if args.timing:
                        # Reward the full rising and falling trajectories. The original
                        # narrow Gaussian saturates when a high kick ends too early.
                        zref=soles[key,idx,...,2].amin(-1)
                        amount=((zref-.005)/.025).clamp(0,1)
                        diff_h=(clearance-zref).abs()
                        accuracy=(1.+diff_h/(.012+.12*zref.clamp_min(0))).reciprocal()
                        early=(force/40.).clamp(0,1)
                        reward+=(amount*(1.05*accuracy-.48*early)).sum(1)
                        reward-=.5*(diff_h/.15).clamp_max(1.).sum(1)
                    if args.balance:
                        # A short preview of the horizontal capture-point error
                        # rewards bringing momentum back over the support foot.
                        capture=err[:,0,:2]+.28*err[:,1,:2]
                        reward+=.85*torch.exp(-310*capture.square().sum(1))
                        reward+=.42*torch.exp(-26*rot)+.24*torch.exp(-.45*av)
                        reward+=1.5*end*(~term)-3.*term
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
