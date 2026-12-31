"""U4.6.7 formal continuation. Restore all C1 PPO state, refresh priorities after each check."""
import os,time,json,sys,traceback,argparse
from unittest.mock import patch
import c1
from bank466 import U,inputs,np,read,save,digest,HERE
from bank44 import Bank
from c1_train import setup,manifest
from src.d20_monitor import Meter
from pathlib import Path

from defaults466 import defaults
from compare466 import score as group_score
BANK=U
U=U.parent/'U467'

def dashboard():
    events=(U/'events.txt').read_text(encoding='utf8')
    rows=[]
    for f in sorted(U.glob('*/result.json')):
        m=read(f);rows.append(f"<tr><td>{f.parent.name}<td>{m['envs']}<td>{m['mode']}<td>{m['rounds']}<td>{m['sps']:,}<td>{m['free_pct']}%<td>{m['old_fraction']:.1%}")
    html='<meta charset=utf-8><meta http-equiv=refresh content=8><title>H1 U4.6.7</title><style>body{background:#0e1c2f;color:#ddeaf6;font:16px/1.7 system-ui;margin:4%}td,th{padding:6px 16px;border-bottom:1px solid #365068}h1{color:#83ebce}pre{line-height:1.7}</style><h1>爱音 H1 · U4.6.7</h1><p>C1　/　L　/　1,000 条训练动作　/　120 Hz · 30 Hz</p><table><tr><th>试验<th>并行<th>方案<th>轮次<th>稳态步/秒<th>最低余量<th>旧样本占比'+''.join(rows)+'</table><pre>'+'\n'.join(events.splitlines()[::-1])+'</pre>'
    checks=''
    for p in sorted(U.glob('*/metrics*.json')):
        v=read(p)
        checks+=f"<tr><td>{v['step']}<td>{v['old']['passed']}<td>{v['old']['retained']}<td>{v['old']['forgetting_pp']:.3f}<td>{v['added']['passed']}<td>{v['total']}<td>{v['rate']:.2%}"
    html=html.replace('<pre>', '<h2>训练内验收 · 每条 24 个位置</h2><table><tr><th>轮次<th>旧 /327<th>保留 /323<th>遗忘 pp<th>新增 /673<th>合计<th>位置通过率'+checks+'</table><pre>')
    (U/'dashboard.html').write_text(html,encoding='utf8')

def train(env,folder,meter,meta,data,lengths,history,args,log):
    import torch,eval44
    from src import u44
    from src.u444 import initialize,obs,errors,NOBS,NA
    from src.u42 import FootSensors
    initial=args.start;end=args.rounds
    prior=history
    n=env.count;d=env.device
    advance=FootSensors(env).advance
    bank=Bank(data,lengths,d)
    keys=list(meta)
    rows=torch.arange(n,device=d)
    native=torch.tensor([v['native_steps'] for v in meta.values()],device=d)
    size='C'
    actor,critic,pa,pc=setup(d,True)
    teacher=c1.actor(d).requires_grad_(False) if args.mode=='teacher' else None
    protected=torch.tensor([i<327 and history[k]['pass_rate']>=.90 for i,k in enumerate(meta)],device=d)
    assert all(torch.equal(actor.state_dict()[k],v.to(d)) for k,v in c1.state()['model'].items())
    if initial:
        base=U/args.resume
        path=base/f'policy{initial:04}.pt'
        assert digest(path)==read(base/'progress.json')['checks'][str(initial)]['sha256']
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['step']==initial and ck['parent']==defaults()['parent'] and ck['envs']==n and ck['mode']=='teacher'
        for module,label in zip((actor,critic,pa,pc),('model','critic','pa','pc')):module.load_state_dict(ck[label])
        torch.cuda.set_rng_state(ck['rng'])
        history=read(base/f'check{initial:04}.json')
    lr=pa.param_groups[0]['lr']
    upper=torch.tensor([*range(49,52),*range(60,67),*range(73,80)],device=d)
    config=dict(schema='u450.1',nobs=NOBS,parent=manifest()['files']['policy1920.pt'] ,size=size,seed=450,mode=args.mode,envs=n)
    save(folder/'meta.json',meta)
    def evaluate():
        torch.set_float32_matmul_precision('highest')
        with patch.object(eval44,'obs',obs): result=eval44.evaluate(env,actor,bank,meta)
        torch.backends.cuda.matmul.allow_tf32=True
        return result
    def score(items):
        return dict(total=sum(v['pass_rate']>=.5 for v in items.values()),rate=float(np.mean([v['pass_rate'] for v in items.values()])))
    def report(it,r):
        log(f"{size} 第 {it} 轮 训练内 {r['total']}/1000　位置通过率 {r['rate']:.2%}")
    checks={}
    def sampling():
        w=np.array([(1+6*(1-history[k]['pass_rate']))*(1.6 if meta[k]['name'].split()[0] in ('高速移动','转向','后退侧移','行进摆臂','持续单脚支撑') else 1.) for k in keys])
        if args.mode!='natural':
            w[:327]*=.30/w[:327].sum()
            w[327:]*=.70/w[327:].sum()
        log(f"旧动作重置概率 {w[:327].sum()/w.sum():.3%}")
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
            if (it-1)%120==0:
                priority=sampling()
                boundary=torch.minimum(native,torch.tensor([round(history[k]['steps']) for k in keys],device=d))
                struggle=torch.tensor([history[k]['pass_rate']<.8 for k in keys],device=d)
                save(folder/f'resets{it:04}.json',dict(zip(keys,priority.tolist())))
                reset(rows)
            with torch.no_grad():
                batch=[];anchors=[];masks=[]
                before=seen.clone()
                for tick in range(24):
                    z=env.state()
                    cur=bank(key,idx)
                    x=obs(z,cur[:,:348],prev)
                    mu=actor(x)
                    if teacher is not None:
                        anchors.append(teacher(x))
                        masks.append(protected[key])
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
                if teacher is not None:T=torch.cat(anchors);F=torch.cat(masks)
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
                    if teacher is not None:
                        loss+=.22*((m-T[ids]).square().sum(1)*50.*F[ids]).mean()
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
            if teacher is not None:del T,F,anchors,masks
            old=int(samples[:327].sum())
            step=dict(step=it,sec=timings[-1],kl=mean_kl,lr=lr,old=old,**gpu)
            with (folder/'steps.jsonl').open('a') as f:f.write(json.dumps(step)+'\n')
            if it%3==0 or it==initial+1:log(f"{size} 组 PPO {it} 轮　{rate:,} 步/秒　KL {mean_kl:.4f}　最低余量 {gpu['free_pct']}%")
            del X,A,M,V,W,D,x,returns,adv
            if gpu['min_free_mib']<850:raise RuntimeError('GPU margin')
            if it%120==0:
                torch.cuda.empty_cache()
                history=evaluate()
                old_score=group_score(history,prior,keys[:327])
                added_score=group_score(history,prior,keys[327:])
                save(folder/f'metrics{it:04}.json',dict(step=it,old=old_score,added=added_score,**score(history)))
                torch.cuda.empty_cache()
                stats=score(history);report(it,stats)
                save(folder/f'check{it:04}.json',history)
                path=folder/f'policy{it:04}.pt'
                torch.save(dict(**config,step=it,model=actor.state_dict(),critic=critic.state_dict(),pa=pa.state_dict(),pc=pc.state_dict(),rng=torch.cuda.get_rng_state()),path)
                checks[str(it)]=dict(stats,file=str(path),sha256=digest(path))
                save(folder/'progress.json',dict(step=it,checks=checks,script=digest(Path(__file__)),rate=rate))
    assert int(seen.sum())==(it-initial)*n*24
    counts=np.array([json.loads(x)['slots'] for x in (folder/'coverage.jsonl').read_text().splitlines()]).sum((0,2))
    assert counts.shape==(1000,) and min(counts)>0 and int(counts.sum())==(end-initial)*n*24
    assert all(np.isfinite(timings))
    return dict(**config,rounds=end,timings=timings,sps=round((end-initial-2)*n*24/sum(timings[2:])),checks=checks,old_fraction=float(counts[:327].sum()/counts.sum()),min_samples=int(min(counts)))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--resume')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--rounds',type=int,default=480,help='Cumulative target including previous blocks')
    args=p.parse_args()
    cfg=defaults()
    args.n=cfg['envs'];args.mode=cfg['mode']
    assert args.name.isidentifier() and 0<=args.start<args.rounds and args.start%120==args.rounds%120==0
    assert (args.start==0 and not args.resume) or (args.start and args.resume.isidentifier())
    U.mkdir(exist_ok=True)
    folder=U/args.name
    folder.mkdir()
    (folder/'pid.txt').write_text(str(os.getpid()))
    def log(msg):
        line=time.strftime('%H:%M:%S')+'  '+args.name+'  '+msg
        print(line,flush=True)
        with (U/'events.txt').open('a',encoding='utf8') as f:f.write(line+'\n')
        dashboard()
    log(f'{args.n} 并行 · {args.mode} · {args.rounds} 轮')
    meta,data,lengths,history=inputs()
    meter=Meter()
    start=meter.samples[0][1]
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        import torch
        from src.parallel_h1 import ParallelH1
        torch.set_num_threads(2)
        env=ParallelH1(args.n)
        assert env.substeps==4 and abs(env.dt*120-1)<1e-7
        result=train(env,folder,meter,meta,data,lengths,history,args,log)
        result.update(meter.report(),initial=start,bank=digest(BANK/'bank.json'),script=digest(Path(__file__)))
        save(folder/'result.json',result)
        log(f"完成　{result['sps']:,} 步/秒　最低余量 {result['free_pct']}%")
        rc=0
    except BaseException:
        traceback.print_exc();log('异常中止，请查日志')
    finally:meter.finish(folder/'gpu.json');app.close(exit_code=rc)
    raise SystemExit(rc)
if __name__=='__main__':main()
