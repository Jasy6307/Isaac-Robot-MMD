"""U4.5.1. Resume only C. No teacher, historical inputs, or changes to PPO rewards."""
from train450 import *
from standalone450 import load_bank,DEFAULT
U=ROOT/'U451'
BASE=ROOT/'U450/Cplus'
END=1920
def log(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S')+'  '+msg
    print(line,flush=True)
    with (U/'events.txt').open('a',encoding='utf8') as f:f.write(line+'\n')
    lines=(U/'events.txt').read_text(encoding='utf8').splitlines()
    rows=''.join('<tr><td>'+x+'</td></tr>' for x in lines[::-1] if '训练内' in x)
    (U/'dashboard.html').write_text('<meta charset=utf-8><meta http-equiv=refresh content=15><style>body{margin:4%;background:#112137;color:#ccedf7;font:16px/1.7 system-ui}h2{color:#8de7cd}td{padding:3px 12px;background:#1d3552}</style><h1>爱音 H1 · U4.5.1 / C</h1><p>480 → 1920 · 每 120 轮检查 · 22,016 环境 · 120/30 Hz</p><h2>'+line+'</h2><table>'+rows+'</table><pre>'+'\n'.join(lines[::-1])+'</pre>',encoding='utf8')
def train(env,folder,meter,file,meta,data,size):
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
    from src.u444 import Policy
    from src.u44 import mlp44
    torch.manual_seed(450)
    actor=Policy()
    actor.gain.fill_(1.)
    critic=mlp44(NOBS+4,1,'L')
    assert size=='C'
    saved=read(BASE/'locked.json')
    assert saved['sha256']=='0986ed5bca21282a43d68601605eb1b222cf43c8342bf36d39e182ed1a5583db'
    assert digest(HERE/'continue450.py')==saved['script']
    assert list(read(BASE/'meta.json').items())==list(meta.items())
    initial=480
    checks={'480':{k:saved[k] for k in ('total','rate','file','sha256')}}
    if (U/'progress.json').exists():
        resume=read(U/'progress.json')
        assert resume['script']==digest(Path(__file__)) and resume['bank']==digest(DEFAULT/'seal.json')
        initial=resume['step']
        checks=resume['checks']
    file=Path(checks[str(initial)]['file'])
    assert digest(file)==checks[str(initial)]['sha256']
    state=torch.load(file,map_location='cpu',weights_only=True)
    assert state['parent'] is None and state['step']==initial and state['size']=='C'
    actor.load_state_dict(state['model'])
    critic.load_state_dict(state['critic'])
    parent=None
    actor.to(d);critic.to(d)
    lr=8.4e-5
    pa=torch.optim.Adam(actor.parameters(),lr=lr,fused=True)
    pc=torch.optim.Adam(critic.parameters(),lr=.00045,fused=True)
    upper=torch.tensor([*range(49,52),*range(60,67),*range(73,80)],device=d)
    config=dict(schema='u450.1',nobs=NOBS,parent=parent,size=size,seed=450)
    save(folder/'meta.json',meta)
    pa.load_state_dict(state['pa']);pc.load_state_dict(state['pc'])
    lr=pa.param_groups[0]['lr']
    config['resume_sha256']=digest(file)
    config['base_sha256']=saved['sha256']
    torch.cuda.set_rng_state(state['rng'])
    def evaluate():
        torch.set_float32_matmul_precision('highest')
        with patch.object(eval44,'obs',obs): result=eval44.evaluate(env,actor,bank,meta)
        torch.backends.cuda.matmul.allow_tf32=True
        return result
    def score(items):
        return dict(total=sum(v['pass_rate']>=.5 for v in items.values()),rate=float(np.mean([v['pass_rate'] for v in items.values()])))
    def report(it,r):
        log(f"{size} 第 {it} 轮 训练内 {r['total']}/327　位置通过率 {r['rate']:.2%}")
    history=read(file.parent/f'check{initial:04}.json')
    assert list(history)==keys and score(history)['total']==checks[str(initial)]['total']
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
        for it in range(initial+1,END+1):
            torch.cuda.synchronize()
            start=time.perf_counter()
            gain=1.
            sd=.062
            if (it-1)%120==0:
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
            if it%120==0:
                history=evaluate()
                stats=score(history);report(it,stats)
                save(folder/f'check{it:04}.json',history)
                path=folder/f'policy{it:04}.pt'
                torch.save(dict(**config,step=it,model=actor.state_dict(),critic=critic.state_dict(),pa=pa.state_dict(),pc=pc.state_dict(),rng=torch.cuda.get_rng_state()),path)
                checks[str(it)]=dict(stats,file=str(path),sha256=digest(path))
                save(folder/'progress.json',dict(checks=checks,step=it,script=digest(Path(__file__)),bank=digest(DEFAULT/'seal.json'),timings=timings,sps=rate))
    assert int(seen.sum())==(it-initial)*n*24
    best=max(checks,key=lambda k:(checks[k]['total'],checks[k]['rate'],int(k)))
    selected=checks[best]
    save(folder/'result.json',dict(**config,checks=checks,selected=selected,rounds=it,sps=rate,timings=timings,**meter.report()))
    save(folder/'locked.json',dict(**selected,script=digest(HERE/'train451.py'),step=int(best),bank=digest(DEFAULT/'seal.json')))
    log(f"{size} 锁定第 {best} 轮")

if __name__=='__main__':
    if '--resume' in sys.argv:
        assert (U/'progress.json').exists() and not (U/'locked.json').exists()
    else:U.mkdir()
    (U/f'pid_{os.getpid()}.txt').write_text(str(os.getpid()))
    log('初始化 Isaac Sim · C 长训至 1920')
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
        meta,data=load_bank(DEFAULT)
        for group in ['C']:
            folder=U
            log(group+' 初始化')
            train(env,folder,meter,None,meta,data,group)
            torch.cuda.empty_cache()
        rc=0
    except BaseException:traceback.print_exc()
    finally:meter.finish(U/'gpu.json');app.close(exit_code=rc)
