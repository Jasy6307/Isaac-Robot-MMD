"""U4.3 PPO, shared full motion feedback, GPU PhysX 120/30 Hz."""
from pathlib import Path
import os, time, argparse, traceback, json
from src.d20_monitor import Meter,write
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
p=argparse.ArgumentParser()
p.add_argument('run')
p.add_argument('--start',default='U42d/policy0120.pt')
p.add_argument('--focus',type=float,default=1.0,help='Additional emphasis on dev stability')
p.add_argument('--strength',type=float,default=1.)
p.add_argument('--recover',action='store_true',help='Replay hard balance intervals with extra start coverage')
p.add_argument('--timing',action='store_true',help='Refine swing height trajectories at original timing')
p.add_argument('--balance',action='store_true',help='Give unstable full rollouts priority, including late recovery')
p.add_argument('--n',type=int,default=24576)
p.add_argument('--rounds',type=int,default=480)
p.add_argument('--check',type=int,default=60)
p.add_argument('--seed',type=int,default=4343)
p.add_argument('--sd',type=float,default=.155)
p.add_argument('--end',type=float,default=.065)
p.add_argument('--budget',type=float,default=0.,help='Stop after this many seconds of PPO training, excluding validation')
p.add_argument('--lr',type=float,default=.00016)
p.add_argument('--frontier',action='store_true',help='Restart before repeated losses of balance and learn late recovery')
p.add_argument('--pace',action='store_true',help='Vary speed on training copies only')
p.add_argument('--stop-guide',type=float,default=0.,help='Approach to rest reward on fast clip ends')
p.add_argument('--tail',type=float,default=0.,help='Oversample final braking and recovery during resets')
p.add_argument('--stride',type=float,default=0.,help='Track fast swing placement relative to the pelvis')
p.add_argument('--land',type=float,default=0.,help='Reward a recovery step for high speed endings outside support')
p.add_argument('--coach',type=float,default=0.,help='Auxiliary braking imitation weight, decays to zero')
p.add_argument('--guide-bank',default='U43landing5')
args=p.parse_args()
assert 0.<=args.tail<=.65 and 0.<=args.stop_guide<=4.
assert args.n>=256 and args.n%256==0 and args.n<=32768
assert not args.budget or (args.rounds>=args.check and args.sd==args.end)
assert args.run.isidentifier()
out=root/args.run
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
(out/'entry.py').write_bytes(Path(__file__).read_bytes())
events=[]
meter=Meter()
timings=[]
validations=[]
def record_perf():
    gpu=meter.report()
    elapsed=sum(timings)
    v=timings[3:] if len(timings)>4 else timings
    if v:
        import statistics
        mid=statistics.median(v)
        info=dict(n=args.n,rounds=len(timings),step_samples=args.n*24,seconds=elapsed,
            real_per_s=args.n*24*len(timings)/elapsed,
            median_s=mid,median_per_s=args.n*24/mid,validation_seconds=validations,
            timings=timings,gpu=gpu,wall_seconds=time.monotonic()-begin,parameters=vars(args))
        write(out/'throughput.json',json.dumps(info,indent=2))
        return info
begin=time.monotonic()
def report(msg):
    line=f"{time.strftime('%H:%M:%S')}  {msg}"
    events.append(line)
    print(line,flush=True)
    write(out/'dashboard.html','''<!doctype html><html lang=zh><meta charset=utf-8><meta http-equiv=refresh content=8>
    <title>U4.3 · 爱音真人基础动作训练</title><style>body{background:#111a29;color:#e4eef9;margin:4% auto;width:90%;max-width:1150px;font:16px/1.8 "Microsoft Yahei",sans-serif}
    h1{color:#96e8cd}pre{font:15px/1.9 Consolas,monospace;white-space:pre-wrap}section{border-left:3px solid #90bdef;padding-left:20px}</style>
    <h1>ANON　/　U4.3　真人基础动作训练</h1><section>Isaac Sim　120 / 30 Hz　·　共享残差 PPO　·　'''+str(args.n)+' 并行　·　'+'54 条开发参考 ＋ 21 条扩充 · 接地、转向、后退与急停'+
    '　·　每 8 秒刷新<br>训练回报越高越好。定期整段检查仅用于选权重，最终以独立单环境复核为准。</section><pre>'+'\n'.join(events[::-1])+'</pre></html>')
report('准备 GPU 环境')
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def run():
    import numpy as np,torch
    from src.parallel_h1 import ParallelH1
    from src.motion_library import MotionLibrary,digest
    from src.u41 import obs,Actor,NA,mlp,errors
    from src.u42 import FootSensors,signals
    from src.u43 import prepare,foot_reward
    from src.symmetry import Mirror
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    n=args.n
    horizon=24
    assert n%256==0
    refs=[]
    meta={}
    seals={}
    for name,prefix in [('U43dev','CSDNEP'),('U43extra','AB')]:
        folder=root/name
        lib=MotionLibrary(folder/'library')
        seal=json.loads((folder/'seal.json').read_text(encoding='utf8'))
        assert digest(folder/'manifest.json')==seal['manifest']
        assert digest(folder/'library/library.json')==seal['library']
        seals[name]=digest(folder/'seal.json')
        bank=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
        for k,r in bank.items():
            assert k[0] in prefix and k not in meta and not r['qa']['warnings']
            ref=folder/(k+'.npz')
            assert digest(ref)==r['ref_hash']
            x=lib.get(k)[0].copy()
            assert np.array_equal(x,np.load(ref)['x'])
            refs.append(x)
            meta[k]=r
    keys=list(meta)
    m=len(keys)
    dev=54
    assert m==75 and len(set(r['input_hash'] for r in meta.values()))==m
    assert set(keys[:dev])=={prefix+f'{i:02}' for prefix in 'CSDNEP' for i in range(1,16 if prefix in 'CS' else 7)}
    e=ParallelH1(n)
    sensors=FootSensors(e)
    d=e.device
    mirror=Mirror(e.data)
    from src.pace43 import retime,brake_guide
    if args.pace:
        checks=json.loads((root/'U43perf/augmentation.json').read_text(encoding='utf8'))
        assert set(checks['results'])==set(keys) and checks['algorithm']==digest(Path(__file__).parent/'src/pace43.py')
        refs=refs+[retime(x,rate) for rate in (.7,.84,.94,1.06) for x in refs]
    mirror_offset=len(refs)
    refs=refs+[mirror('reference',torch.tensor(x)).numpy() for x in refs]
    lengths=torch.tensor([len(x)-1 for x in refs],device=d)
    L=int(lengths.max())
    data=[(*prepare(x),brake_guide(x)) for x in refs]
    def make(j):
        arrays=[np.pad(v[j],[(0,L+1-len(v[j]))]+[(0,0)]*(v[j].ndim-1),mode='edge') for v in data]
        return torch.as_tensor(np.stack(arrays),device=d)
    levels,soles,brakes,guides=map(make,range(4))
    check_length=int(lengths[:m].max())
    del data
    if args.land:
        from src.landing43 import landing_hint,landing_reward
        hints=torch.as_tensor(np.stack([landing_hint(x,p) for x,p in zip(refs,soles.cpu().numpy())]),device=d)
        report(f"启用末段落地补偿，原速参考中 {int((hints[:m,4]>0).sum())} 条在最后支撑区前方结束")
    nobs=levels.shape[-1]-155+75+NA
    cfg=dict(schema='u43.1',nobs=nobs,keys=keys,seals=seals,plan=digest(root/'U43split/plan.json'),args=vars(args))
    if args.coach:
        from src.hint43 import table
        gt,files=table(root/args.guide_bank,keys,refs,L,mirror,meta)
        examples=gt.to(d)
        cfg['coach']=dict(selected=files,recipe=digest(Path(__file__).parent/'src/hint43.py'),
                          manifest=digest(root/args.guide_bank/'candidates.json'))
        report(f"启用辅助模仿　{len(files)} 条末段补步　最后 20% 训练仅使用 PPO")
    if args.land:cfg['landing_sha256']=digest(Path(__file__).parent/'src/landing43.py')
    if args.pace or args.stop_guide:cfg['pace_sha256']=digest(Path(__file__).parent/'src/pace43.py')
    write(out/'training.json',json.dumps(cfg,indent=2))
    actor=Actor(nobs).to(d)
    critic=mlp(nobs+4,1).to(d)
    cp=torch.load(root/args.start,weights_only=True,map_location=d)
    if cp['schema']=='u42.1':
        frozen=torch.load(root/'U42/U4.2.pt',map_location=d,weights_only=True)
        assert all(torch.equal(w,frozen['model'][k]) for k,w in cp['model'].items())
        pad=nobs-cp['nobs']
        cp['model']['net.0.weight']=torch.nn.functional.pad(cp['model']['net.0.weight'],(0,pad))
        wc=cp['critic']['0.weight']
        cp['critic']['0.weight']=torch.cat([wc[:,:-4],wc.new_zeros(len(wc),pad),wc[:,-4:]],1)
    else:
        assert cp['schema']=='u43.1' and cp['seals']==seals and keys==cp['keys']
        assert cp['plan']==cfg['plan']
    actor.load_state_dict(cp['model'])
    critic.load_state_dict(cp['critic'])
    cfg['parent_sha256']=digest(root/args.start)
    write(out/'training.json',json.dumps(cfg,indent=2))
    def privileged(x,remain):
        aux=torch.stack((remain/60.,(60-remain).clamp_min(0)/30.,(30-remain).clamp_min(0)/15.,
                         (10-remain).clamp_min(0)*.4),-1)
        return torch.cat([x,aux],-1)
    lr=args.lr
    pa=torch.optim.Adam(actor.parameters(),lr=lr,fused=True)
    pc=torch.optim.Adam(critic.parameters(),lr=.00065,fused=True)
    rows=torch.arange(n,device=d)
    dynamic=((soles[...,2].amin(-1)>.025).any(-1).float().sum(1)>6).float()[:m]
    prior=1.+dynamic*.85
    # Preserve previous movements while spending more samples on brisk transitions.
    prior[42:]+=1.25
    prior[:dev]*=args.focus
    priority=prior.clone()
    hard=torch.zeros(m,device=d)
    failure_step=lengths[:m].float().clone()
    last=torch.zeros(n,2,4,3,device=d)
    near=torch.zeros(n,2,4,dtype=torch.bool,device=d)
    advance=sensors.advance
    frac=0.
    @torch.no_grad()
    def reset(ids,ratio):
        size=len(ids)
        k=torch.multinomial(priority,size,replacement=True)
        if args.pace:
            a=torch.rand(size,device=d)
            augment=.52-.34*frac
            speed=sum((a<augment*threshold).long() for threshold in (1.,.73,.40,.1))
            k=k+m*speed
        k=k+(torch.rand(size,device=d)<.20).long()*mirror_offset
        start=(torch.rand(size,device=d)*(lengths[k%m]-12)).long()
        t=torch.where(torch.rand(size,device=d)<ratio,0,start)
        if args.recover:
            early=(failure_step[k%m]-torch.rand(size,device=d)*42.-17.).long().clamp_min(0)
            t=torch.where(torch.rand(size,device=d)<.38*hard[k%m],early,t)
        if args.balance:
            t=torch.where(torch.rand(size,device=d)<(.88*hard[k%m]).clamp_max(.90),0,t)
        if args.frontier:
            # For short failed episodes, sample a mix from the beginning, the
            # approach to the failure, and later reference states. No action
            # or pose is injected into a running episode.
            problem=hard[k%m]
            coin=torch.rand(size,device=d)
            around=(failure_step[k%m]-6.-torch.rand(size,device=d)*26.).long().clamp_min(0)
            around=torch.minimum(around,lengths[k%m]-12)
            t=torch.where(coin<.42*problem,around,t)
            t=torch.where(coin<.14*problem,start,t)
        if args.pace:
            # Convert failure times in native reference frames to the sampled clock.
            cut=lengths[k%m]-60
            t=torch.where(t<cut,(t*(lengths[k]-60)/cut).long(),lengths[k]-60+(t-cut))
            t=torch.minimum(t,lengths[k]-12).clamp_min(0)
        if args.tail:
            p=args.tail*guides[k,lengths[k]-60,4].clamp(0.,1.)
            offset=(torch.rand(size,device=d)*37+6).long()
            t=torch.where(torch.rand(size,device=d)<p,(lengths[k]-60-offset).clamp_min(0),t)
        key[ids],idx[ids]=k,t
        prev[ids]=0.
        near[ids]=False
        e.reset(ids=ids,states=levels[k,t,80:155])
    @torch.no_grad()
    def validate(step):
        torch.cuda.synchronize()
        vstart=time.monotonic()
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
        for i in range(1,check_length+1):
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
            problem+=13.*hard.cpu().numpy()+1.5*np.clip((ns-nc)/8.,0.,1.)
            problem+=4.*np.clip((ns-nc)/np.maximum(ns,8),0,1)
            np.save(out/f'state{step:04}.npy',torch.stack(history).cpu().numpy())
        problem[:dev]*=args.focus*1.40
        problem[dev:]=np.minimum(problem[dev:],18.)
        if args.frontier:
            problem+=45.*hard.cpu().numpy()*np.clip(np.sqrt(lengths[:m].cpu().numpy()/(steps+1.)),1.,2.2)
        priority.copy_(.25*priority+.75*(prior+torch.as_tensor(problem,device=d)))
        write(out/f'check{step:04}.json',json.dumps(info,indent=2,allow_nan=False))
        swing_rate=float(nc.sum()/max(1,ns.sum()))
        brake_err=float(brake.sum()/max(1,nb.sum()))
        metric=float(pm.sum()*3.0+.35*done.sum()+.10*score.sum()+10*swing_rate-62*slip.mean()-22*brake_err-50*diagnostics[2].mean())
        if args.timing:
            # Prefer stable completion, penalize large errors even for short swings.
            metric-=float(7.*(1.-pm).sum()+1.5*miss.sum()+9.*mae.sum())
        metric+=float(18.*(pm[:dev]-1.).sum()-5.*(1.-pm[:dev]).max()-4.*(1.-done[:dev]).sum())
        if args.frontier:
            # Distinguish early from late failures when pass counts are tied.
            coverage=np.minimum(steps/lengths[:m].cpu().numpy(),1.)
            metric-=float(8.*(1.-coverage[:dev]).sum()+3.*(1.-coverage[dev:]).sum())
        report(f"第 {step} 轮检查　开发 {pm[:dev].sum():.2f}/{dev}　扩充 {pm[dev:].sum():.2f}/{m-dev}　跑满 {done.sum():.2f}　滑速 {slip.mean()*100:.2f} cm/s　摆脚 {swing_rate:.1%}　制动误差 {brake_err*100:.2f} cm/s　评分 {metric:.3f}")
        torch.cuda.synchronize()
        validations.append(time.monotonic()-vstart)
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
    budget_text=f"{args.budget:g} 秒采样与更新" if args.budget else f"{args.rounds} 轮"
    if args.budget:report(f"同权重并行测试　{args.n} 环境　预算 {args.budget:g} 秒　每环境 24 步　每轮共 {args.n*24:,} 条")
    report(f"开始　{m} 条原动作和镜像　{n} 环境　每轮 {horizon} 步　{budget_text}")
    for it in range(1,args.rounds+1):
        torch.cuda.synchronize()
        t0=time.monotonic()
        frac=min(1.,sum(timings)/args.budget) if args.budget else it/args.rounds
        sd=args.sd+(args.end-args.sd)*frac
        ratio=.18+.37*frac
        if args.recover:ratio=.40+.24*frac
        with torch.no_grad():
            batch=[]
            if args.coach:targets=[]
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
                if args.coach:targets.append(examples[key,idx])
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
                weight=args.strength*min(1.,.55+(.45*frac if args.budget else it/180))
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
                # Lateral/heading control during cuts and velocity reversals.
                turn=(nxt[:,17].abs()*.50).clamp_max(1.)
                fast=(nxt[:,12:14].norm(dim=1)-.65).clamp(0,1)
                reward+=(.16+.32*turn+.23*fast)*torch.exp(-16*rot-9*err[:,1,1].square())
                reward+=.22*torch.exp(-150*pos-6*vel)+.18*torch.exp(-30*dv.square())
                reward+=.25*hold*torch.exp(-650*err[:,0,:2].square().sum(1))
                if args.frontier:
                    # Keep informative gradients when the narrow capture reward
                    # saturates, including the approach to fast foot switches.
                    look=err[:,0,:2]+.23*err[:,1,:2]
                    stable=1./(1.+32.*look.square().sum(1)+7.*rot)
                    reward+=.7+1.45*stable+.55*torch.exp(-450.*err[:,0,2].square())
                    reward+=.48*torch.exp(-10.*tilt[:,:2].square().sum(1)-.22*av)
                    reward+=.42*torch.exp(-10.*pos-1.4*vel)-term*6.
                if args.stop_guide:
                    g=guides[key,idx]
                    dp=z[:,:2]-g[:,:2]
                    dv=z[:,7:9]-g[:,2:4]
                    on=g[:,4]*args.stop_guide
                    cp_error=(dp+.22*dv).square().sum(1)
                    # Wide target on the approach, narrow terminal speed target.
                    reward+=on*(1.3/(1.+50*cp_error)+.9/(1.+3.*dv.square().sum(1)))
                    reward+=on*hold*1.2/(1.+35.*dv.square().sum(1))
                    # Penalize total horizontal distance travelled in the hold.
                    # The tight exponential alone has little gradient at a fast landing.
                    travel=z[:,7:9].norm(dim=1)
                    reward-=args.stop_guide*hold*(1.35*travel.clamp_max(1.8)+.45*travel/(.04+travel))
                if args.stride:
                    # Projecting absolute position alone saturates when a foot catches
                    # on the floor. Keep a broad placement signal relative to the pelvis
                    # and suppress early landing during fast forward travel.
                    target=soles[key,idx]
                    rate=30.*(target-soles[key,idx-1]).mean(2)[...,:2].norm(dim=2)
                    swing_weight=((rate-.65)/2.).clamp(0.,1.)
                    local_error=(foot-target)[...,:2].mean(2)-(z[:,:2]-nxt[:,:2])[:,None]
                    distance=local_error.square().sum(-1)
                    clearance=target[...,2].amin(2)
                    early=(clearance>.012)&(force>10.)
                    wide=(1.+27.*distance).reciprocal()
                    reward+=args.stride*(swing_weight*(1.2*wide-1.*early)).sum(1)
                    reward-=args.stride*(.6*(1.-wide)).sum(1)
                if args.land:
                    reward+=args.land*landing_reward(hints[key],lengths[key]-60-idx,foot,force,z)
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
            if args.coach:bc=torch.cat(targets)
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
                if args.coach and frac<.8:
                    supervision=bc[ids]
                    residual=(m2[:,3:]-supervision[:,4:]).square().mean(1)
                    loss+=args.coach*min(1.,(.8-frac)/.45)*(supervision[:,0]*residual).mean()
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
        torch.cuda.synchronize()
        timings.append(time.monotonic()-t0)
        last_step=bool(args.budget and sum(timings)>=args.budget)
        if it==1 or it%5==0 or last_step:
            current=record_perf()
            if current['gpu']['min_free_mib']<850:
                raise RuntimeError("Device reserve low. Preserve prior runs and stop.")
            elapsed=time.monotonic()-begin
            report(f"第 {it:4}/{args.rounds} 轮　回报 {float(W.mean()):.4f}　重置 {int(D.sum()):5}　KL {mean_kl:.4f}　学习率 {lr:.6f}　{int(elapsed)} s　{current['real_per_s']:,.0f} 步/s　最低余量 {current['gpu']['free_pct']:.1f}%")
        if it%args.check==0 or it==args.rounds or last_step:
            # Keep one complete pre-validation checkpoint even if diagnostics fail.
            torch.save(dict(**cfg,step=it,model=actor.state_dict(),critic=critic.state_dict(),metric=None),
                       out/'pending_evaluation.pt')
            metric=validate(it)
            file=out/f'policy{it:04}.pt'
            torch.save(dict(**cfg,step=it,model=actor.state_dict(),critic=critic.state_dict(),metric=metric),file)
            if metric>best:
                best=metric
                write(out/'best.json',json.dumps(dict(path=file.name,metric=metric)))
            reset(rows,ratio)
            if last_step:break
    record_perf()
    report('训练完成')
code=1
try:
    run()
    code=0
except BaseException:traceback.print_exc()
finally:
    try:
        record_perf()
        meter.finish(out/'gpu.json')
    finally:app.close(exit_code=code)
