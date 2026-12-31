"""C1 PPO from scratch or the sealed C1 optimizer state, always in a new directory."""
from c1 import os,sys,traceback,patch,Path,manifest,state,dataset,save,digest,SEAL
import time,json
import numpy as np
from bank44 import Bank

def setup(device,resume):
    import torch
    from src.u444 import Policy,NOBS
    from src.u44 import mlp44
    torch.manual_seed(450)
    actor=Policy()
    actor.gain.fill_(1.)
    critic=mlp44(NOBS+4,1,'L')
    with torch.no_grad():
        actor.net[-1].weight.mul_(.05)
        actor.net[-1].bias.zero_()
    actor.to(device);critic.to(device)
    pa=torch.optim.Adam(actor.parameters(),lr=8.4e-5,fused=True)
    pc=torch.optim.Adam(critic.parameters(),lr=.00045,fused=True)
    torch.manual_seed(450)
    if resume:
        ck=state()
        actor.load_state_dict(ck['model']);critic.load_state_dict(ck['critic'])
        pa.load_state_dict(ck['pa']);pc.load_state_dict(ck['pc'])
        assert pa.state and pc.state
        if device!='cpu':torch.cuda.set_rng_state(ck['rng'])
    return actor,critic,pa,pc

def launch(folder,action,rounds,check):
    from src.d20_monitor import Meter
    resume=action=='continue'
    initial=1920 if resume else 0
    if rounds is None:rounds=120 if resume else 1920
    if rounds<=0:raise ValueError('Positive additional rounds required')
    end=initial+rounds
    if check:
        import torch
        torch.set_num_threads(2)
        meta,data=dataset()
        a,v,pa,pc=setup('cpu',resume)
        if resume:
            ck=state()
            for name,net in [('model',a),('critic',v)]:
                assert all(torch.equal(t,ck[name][k]) for k,t in net.state_dict().items())
        print('CPU preflight only',action,initial,end,len(meta),len(pa.state),len(pc.state))
        return
    folder.mkdir(parents=True)
    (folder/'pid.txt').write_text(str(os.getpid()))
    save(folder/'protocol.json',dict(action=action,start=initial,end=end,seed=450,baseline=SEAL))
    def log(msg):
        print(msg,flush=True)
        events=folder/'events.txt'
        with events.open('a',encoding='utf8') as f:f.write(time.strftime('%H:%M:%S')+' '+msg+'\n')
        (folder/'dashboard.html').write_text('<meta charset=utf-8><meta http-equiv=refresh content=10><h1>H1 · C1 · '+str(initial)+' → '+str(end)+'</h1><pre>'+events.read_text(encoding='utf8')+'</pre>',encoding='utf8')
    log('Dashboard '+(folder/'dashboard.html').as_uri())
    meter=Meter()
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        import torch
        from src.parallel_h1 import ParallelH1
        torch.set_num_threads(2)
        env=ParallelH1(22016)
        assert env.substeps==4 and abs(env.dt*120-1)<1e-7
        train(env,folder,meter,*dataset(),initial,end,log)
        rc=0
    except Exception:traceback.print_exc()
    finally:meter.finish(folder/'gpu.json');app.close(exit_code=rc)
    raise SystemExit(rc)

def train(env,folder,meter,meta,data,initial,end,log):
    import torch,eval44
    from src import u44
    from src.u444 import initialize,obs,errors,NOBS,NA
    from src.u42 import FootSensors
    n=env.count;d=env.device
    advance=FootSensors(env).advance
    bank=Bank(np.concatenate(data),list(map(len,data)),d)
    keys=list(meta)
    rows=torch.arange(n,device=d)
    native=torch.tensor([v['native_steps'] for v in meta.values()],device=d)
    size='C'
    actor,critic,pa,pc=setup(d,initial>0)
    lr=pa.param_groups[0]['lr']
    upper=torch.tensor([*range(49,52),*range(60,67),*range(73,80)],device=d)
    config=dict(schema='u450.1',nobs=NOBS,parent=manifest()['files']['policy1920.pt'] if initial else None,size=size,seed=450)
    save(folder/'meta.json',meta)
    torch.save(dict(**config,step=initial,model=actor.state_dict(),critic=critic.state_dict()),folder/'init.pt')
    def evaluate():
        torch.set_float32_matmul_precision('highest')
        with patch.object(eval44,'obs',obs): result=eval44.evaluate(env,actor,bank,meta)
        torch.backends.cuda.matmul.allow_tf32=True
        return result
    def score(items):
        return dict(total=sum(v['pass_rate']>=.5 for v in items.values()),rate=float(np.mean([v['pass_rate'] for v in items.values()])))
    def report(it,r):
        log(f"{size} 第 {it} 轮 训练内 {r['total']}/327　位置通过率 {r['rate']:.2%}")
    checks={}
    history=evaluate()
    save(folder/f'check{initial:04}.json',history)
    report(initial,score(history))
    def sampling():
        w=np.array([(1+6*(1-history[k]['pass_rate']))*(1.6 if meta[k]['name'].split()[0] in ('高速移动','转向','后退侧移','行进摆臂','持续单脚支撑') else 1.) for k in keys])
        return torch.tensor(w/w.sum(),device=d,dtype=torch.float32)
    seen=torch.zeros(len(keys)*3,dtype=torch.long,device=d)
    key=rows*0
    idx=key.clone()
    last=torch.zeros(n,2,4,3,device=d)
    near=torch.zeros(n,2,4,device=d,dtype=torch.bool)
    prev=torch.zeros(n,NA,device=d)
    timings=[]
    recovery=torch.zeros(n,device=d)
    loaded=torch.zeros(n,2,device=d,dtype=torch.bool)
    @torch.no_grad()
    def reset(ids):
        k=torch.multinomial(priority,len(ids),replacement=True)
        prob=torch.rand(len(ids),device=d)
        t=(torch.rand(len(ids),device=d)*native[k]).long()
        # Replay the approach to a recent failure, never initialize in a hold or synthetic step.
        approach=(boundary[k]-torch.randint(12,43,k.shape,device=d)).clamp_min(0)
        t=torch.where((prob<.72)&struggle[k],approach,t)
        t=torch.where(prob<.47,0,t)
        key[ids]=k
        idx[ids]=t
        prev[ids]=0
        near[ids]=False
        recovery[ids]=0
        loaded[ids]=False
        env.reset(ids=ids,states=bank(k,t)[:,80:155])
    with patch.object(u44,'errors',errors):
        for it in range(initial+1,end+1):
            torch.cuda.synchronize()
            start=time.perf_counter()
            gain=1.
            sd=.062
            if (it-1)%(48 if it<=480 else 120)==0:
                priority=sampling()
                boundary=torch.minimum(native,torch.tensor([round(history[k]['steps']) for k in keys],device=d))
                struggle=torch.tensor([history[k]['pass_rate']<.8 for k in keys],device=d)
                save(folder/f'resets{it:04}.json',dict(zip(keys,priority.tolist())))
                reset(rows)
            with torch.no_grad():
                batch=[]
                before=seen.clone()
                for tick in range(24):
                    z=env.state()
                    cur=bank(key,idx)
                    x=obs(z,cur[:,:348],prev)
                    mu=actor(x)
                    raw=u44.privileged(x,bank.lengths[key]-idx)
                    v=critic(actor.adapt(raw)).flatten()
                    a=mu+torch.randn_like(mu)*sd
                    phase=(idx>=native[key]).long()+(idx>=bank.lengths[key]-60).long()
                    seen.scatter_add_(0,3*key+phase,torch.ones_like(idx))
                    idx.add_(1)
                    nxt=bank(key,idx)
                    cmd,u=actor.command(a,prev,nxt)
                    z,foot,force=advance(cmd)
                    prior_contact=near.any(-1)
                    rew,stop,near=u44.rewards(z,nxt,foot,force,prev,u,idx,bank.lengths[key],last,near)
                    # Scoring uses world horizontal error even when the target pelvis is inclined.
                    remaining=bank.lengths[key]-idx
                    pos=z[:,:2]-nxt[:,:2]
                    vel=z[:,7:9]-nxt[:,12:14]
                    stopxy=(pos+.23*vel).square().sum(-1)
                    rew+=(remaining<60)*(.8/(1.+vel.square().sum(-1)/.0036)+.8/(1.+pos.square().sum(-1)/.0025))
                    rew+=((remaining>=60)&(remaining<72))*(.85/(1.+stopxy/.0064))
                    # Emphasize large pelvis inclinations, and world XY braking at touchdown.
                    incline=(nxt[:,9:11].norm(dim=1)*4).clamp_max(1)
                    tilt=errors(z,nxt)[1][:,:2].square().sum(1)
                    rew+=incline*(1.6/(1+155*tilt)+.55*torch.exp(-700*tilt))
                    contact=(force>30)&(~prior_contact)
                    rew+=contact.any(1)*(.75/(1+180*stopxy)+.35/(1+12*vel.square().sum(1)))
                    # Track future root error during load transfer, including the next 0.3 s.
                    support=nxt[:,348:372].reshape(-1,2,4,3)[:,:,:,2].amin(-1)<.025
                    single=support.sum(1)==1
                    now=(force>35)|(loaded&(force>15))
                    landing=((~loaded)&now).any(1)&(idx>1)
                    loaded=now
                    recovery=torch.where(landing,1.,(recovery-1/9).clamp_min(0))
                    arms=nxt.index_select(1,upper).square().mean(1).clamp_max(4)*.25
                    dynamic=(nxt[:,12:14].norm(dim=1)*.55+nxt[:,17].abs()*.3).clamp_max(1)
                    moving=(remaining>=60).float()
                    balance=.52/(1+120*stopxy)+.22/(1+12*vel.square().sum(1))+.26/(1+75*tilt)
                    rew+=balance*(.85*recovery+moving*(.65*arms+.45*dynamic+.55*single))
                    rew+=moving*single*.35*(support==now).all(1)
                    last=foot
                    batch.append((raw,a,mu,v,rew,stop))
                    prev=u
                    ids=stop.nonzero().flatten()
                    if len(ids):reset(ids)
                x=obs(env.state(),bank(key,idx)[:,:348],prev)
                ret=critic(actor.adapt(u44.privileged(x,bank.lengths[key]-idx))).flatten()
                advantage=0.
                advs=[]
                for _,_,_,v,r,done in reversed(batch):
                    advantage=r-v+.978*(~done)*(ret+.945*advantage)
                    ret=v
                    advs.append(advantage)
                adv=torch.cat(advs[::-1])
                X,A,M,V,W,D=[torch.cat(col) for col in zip(*batch)]
                del batch
                returns=adv+V
                adv=(adv-adv.mean())/(adv.std()+1.e-6)
            kl=[]
            for epoch in range(4):
                for ids in torch.randperm(len(X),device=d).chunk(6):
                    x=actor.adapt(X[ids])
                    m=actor.net(x[:,:NOBS])
                    delta=m-M[ids]
                    k=delta.square().sum(-1)*(.5/(sd*sd))
                    logratio=((A[ids]-M[ids])*delta).sum(-1)/(sd*sd)-k
                    ratio=logratio.clamp(-16,10).exp()
                    a=adv[ids]
                    loss=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
                    loss+=.0015*m.square().mean()
                    pa.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
                    pa.step()
                    value_loss=(critic(x).flatten()-returns[ids]).square().mean()
                    pc.zero_grad(set_to_none=True)
                    value_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(),2.)
                    pc.step()
                    kl.append(k.detach().mean())
            mean_kl=float(torch.stack(kl).mean())
            if mean_kl>.025:lr=max(.000002,lr/1.45)
            elif mean_kl<.010:lr=min(.00025,lr*1.25)
            pa.param_groups[0]['lr']=lr
            assert np.isfinite(mean_kl) and torch.isfinite(W).all()
            torch.cuda.synchronize()
            timings.append(time.perf_counter()-start)
            samples=(seen-before).reshape(-1,3)
            count=samples.sum(0).tolist()
            assert sum(count)==n*24 and int(seen.sum())==(it-initial)*n*24
            gpu=meter.report()
            with (folder/'coverage.jsonl').open('a') as f:
                import json
                f.write(json.dumps(dict(step=it,slots=samples.tolist()))+'\n')
            rate=round(n*24*(it-initial)/sum(timings))
            if it%12==0 or it==initial+1:log(f"{size} 组 PPO {it} 轮　{rate:,} 步/秒　KL {mean_kl:.4f}　最低余量 {gpu['free_pct']}%")
            del X,A,M,V,W,D,x,returns,adv
            if gpu['min_free_mib']<850:raise RuntimeError('GPU margin')
            if it==end or it%(48 if it<=480 else 120)==0:
                history=evaluate()
                stats=score(history);report(it,stats)
                save(folder/f'check{it:04}.json',history)
                path=folder/f'policy{it:04}.pt'
                torch.save(dict(**config,step=it,model=actor.state_dict(),critic=critic.state_dict(),pa=pa.state_dict(),pc=pc.state_dict(),rng=torch.cuda.get_rng_state()),path)
                checks[str(it)]=dict(stats,file=str(path),sha256=digest(path))
                save(folder/'progress.json',dict(step=it,checks=checks,script=digest(Path(__file__)),rate=rate))
    assert int(seen.sum())==(it-initial)*n*24
    selected=checks[str(end)]
    save(folder/'result.json',dict(**config,checks=checks,selected=selected,rounds=it,sps=rate,timings=timings,**meter.report()))
    save(folder/'locked.json',dict(**selected,step=end,script=digest(Path(__file__)),bank=manifest()['files']['train/seal.json']))
    log(f"{size} 锁定第 {end} 轮")
