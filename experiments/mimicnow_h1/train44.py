"""Sequential controlled PPO trials on one Isaac Lab scene. No test set loading."""
import argparse,sys,os,time,traceback,shutil
from bank44 import *
from src.d20_monitor import Meter

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('job')
    p.add_argument('--arms',nargs='+',default=['AS','BS','CS','DS'])
    p.add_argument('--pilot',default='U44pilot')
    p.add_argument('--n',type=int,default=8192)
    p.add_argument('--rounds',type=int,default=36)
    p.add_argument('--check',type=int,default=12)
    p.add_argument('--seed',type=int,default=4401)
    p.add_argument('--perf',action='store_true')
    p.add_argument('--resume',action='store_true',help='Resume at latest saved evaluation boundary, resetting physics')
    p.add_argument('--stop-after',type=int,default=0)
    p.add_argument('--distill',type=float,default=.22)
    p.add_argument('--lr',type=float,default=.000075)
    p.add_argument('--bank-slots',type=int,default=0,help='Measured allocation and lookup stress, benchmark only')
    cfg=p.parse_args()
    assert cfg.job.isidentifier() and cfg.pilot.isidentifier() and cfg.n%256==0 and 256<=cfg.n<=32768
    assert all(len(a)==2 and a[0] in 'ABCD' and a[1] in 'SML' for a in cfg.arms) and len(set(cfg.arms))==len(cfg.arms)
    assert (not cfg.perf or cfg.rounds>=4) and (cfg.perf or cfg.bank_slots==0)
    assert cfg.check>0 and cfg.distill>0 and cfg.lr>0
    return cfg

def experiment(args,job,meter):
    import torch
    from src.parallel_h1 import ParallelH1
    from src.u42 import FootSensors
    from src.u41 import obs,NA
    from src.u44 import models,sampling,privileged,rewards
    from eval44 import library,evaluate,groups
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    n=args.n
    env=ParallelH1(n)
    assert env.substeps==4 and abs(env.dt*120-1)<1.e-7
    d=env.device
    advance=FootSensors(env).advance
    bank,meta=library(args.pilot,False,d,job)
    keys=list(meta)
    old=torch.tensor([v['group']=='old' for v in meta.values()],device=d)
    foundation=torch.tensor([k in ('C02','C03','C04','C09','C10','C12','C13','C14') for k in keys],device=d)
    assert old.sum()==75 and (~old).sum()>0 and all(i['group'] in ('old','new') for i in meta.values())
    if args.bank_slots:
        from bank44 import Bank
        assert args.bank_slots>=len(keys)
        base=bank.lengths.tolist()
        packed=bank.data.cpu().numpy()
        off=bank.offset.tolist()
        data=[packed[a:a+l+1] for a,l in zip(off,base)]
        extended=[data[j%len(data)] for j in range(args.bank_slots)]
        bank=Bank(np.concatenate(extended),list(map(len,extended)),d)
    rows=torch.arange(n,device=d)
    baseline=None
    if (job/'baseline.json').is_file():baseline=read(job/'baseline.json')
    def trial(arm):
        nonlocal baseline
        folder=job/arm
        if args.resume and (folder/'result.json').is_file():return
        folder.mkdir(exist_ok=args.resume)
        method,size=arm
        tag=args.job+'_'+arm if args.perf or args.job not in ('forget','forget2','size') else arm
        stage='perf' if args.perf else ('forget' if size=='S' else 'size')
        torch.manual_seed(args.seed)
        actor,critic,teacher=models(size,d)
        lr=args.lr
        pa=torch.optim.Adam(actor.parameters(),lr=lr,fused=True)
        pc=torch.optim.Adam(critic.parameters(),lr=.00045,fused=True)
        params=sum(p.numel() for m in (actor,critic) for p in m.parameters())
        actor_params=sum(p.numel() for p in actor.parameters())
        base=dict(run=tag,method=method,size=size,n=n,rounds=args.rounds,stage=stage,params=params,actor_params=actor_params,seed=args.seed)
        # The expanded actor must reproduce S before the first optimizer step.
        with torch.no_grad():
            test=bank(torch.arange(len(keys),device=d),0)
            xt=obs(test[:,80:155],test[:,:348],test.new_zeros(len(keys),NA))
            diff=float((actor(xt)-teacher(xt)).abs().max())
            assert diff<.0005,diff
        cfg=dict(**base,schema='u44.1',nobs=283,parent=HASH,pilot=args.pilot,recipe=read(job/'protocol.json'),
                 init_delta=diff,step_size=n*24)
        save(folder/'config.json',cfg)
        torch.manual_seed(args.seed)
        torch.cuda.synchronize()
        head=len(meter.samples)
        timings=[]; checkpoints={}
        seen=torch.zeros(len(keys),dtype=torch.long,device=d)
        key=rows.clone()*0;idx=key.clone()
        prev=torch.zeros(n,NA,device=d)
        last=torch.zeros(n,2,4,3,device=d)
        near=torch.zeros(n,2,4,device=d,dtype=torch.bool)
        history=baseline
        start=0
        if args.resume and (folder/'latest.json').exists():
            latest=read(folder/'latest.json')
            assert digest(folder/latest['file'])==latest['sha256']
            state=torch.load(folder/latest['file'],map_location=d,weights_only=True)
            actor.load_state_dict(state['model']);critic.load_state_dict(state['critic'])
            pa.load_state_dict(state['pa']);pc.load_state_dict(state['pc'])
            start=state['step'];timings=state['timings'];checkpoints=state['checkpoints']
            history=read(folder/f'check{start:04}.json')
            seen.copy_(state['seen'])
            lr=pa.param_groups[0]['lr']
            torch.cuda.set_rng_state(state['rng'].cpu())
        priority=None
        def emit(kind,step,msg,**extra):
            gpu=meter.report(head)
            seconds=sum(timings)
            rate=round(n*24*len(timings)/seconds) if seconds else 0
            if kind=='perf':rate=round(n*24*(len(timings)-2)/sum(timings[2:]))
            fields=dict(**base,step=step,seconds=seconds,sps=rate,**gpu,**extra)
            event(kind,msg=msg,**fields)
            if gpu['min_free_mib']<850:raise RuntimeError('Stop before exhausting GPU memory')
            return fields
        def check(step):
            nonlocal baseline,history
            metrics=evaluate(env,actor,bank,meta)
            if baseline is None:
                assert not step
                baseline=metrics
                save(job/'baseline.json',metrics)
            history=metrics
            stats=groups(metrics,baseline)
            checkpoints[str(step)]=stats
            save(folder/f'check{step:04}.json',metrics)
            emit('check',step,f"原组 {stats['old']:.2%}　新增 {stats['new']:.2%}　遗忘 {stats['forgot']:.2%}",items=metrics,**stats)
        emit('start',start,f'{arm} 初始化，{n:,} 并行，{params:,} 个参数')
        if not args.perf and start==0:check(0)
        def rates(stats):
            if stats is None:return torch.ones(len(keys),device=d)
            return torch.tensor([stats[k]['pass_rate'] for k in keys],device=d)
        reference=rates(baseline)
        @torch.no_grad()
        def reset(ids,ratio):
            l=len(ids)
            k=torch.multinomial(priority,l,replacement=True)
            if args.bank_slots:
                copies=1+(args.bank_slots-1-k)//len(keys)
                k=k+(torch.rand(l,device=d)*copies).long()*len(keys)
            t=(torch.rand(l,device=d)*(bank.lengths[k]-12)).long()
            t=torch.where(torch.rand(l,device=d)<ratio,0,t)
            key[ids],idx[ids]=k,t
            prev[ids]=0.;near[ids]=False
            env.reset(ids=ids,states=bank(k,t)[:,80:155])
        priority=sampling(method,old,reference,rates(history),foundation)
        reset(rows,.38+.20*start/args.rounds)
        teacher_on=method in 'CD'
        for it in range(start+1,args.rounds+1):
            torch.cuda.synchronize()
            t0=time.perf_counter()
            frac=it/args.rounds
            sd=.104-.032*frac
            with torch.no_grad():
                batch=[]
                for tick in range(24):
                    z=env.state()
                    cur=bank(key,idx)
                    x=obs(z,cur[:,:348],prev)
                    mu=actor(x)
                    input_v=privileged(x,bank.lengths[key]-idx)
                    val=critic(input_v).flatten()
                    act=mu+torch.randn_like(mu)*sd
                    source_id=key%len(keys)
                    seen.scatter_add_(0,source_id,torch.ones_like(source_id))
                    if teacher_on:
                        mask=(old[source_id]&(reference[source_id]>=.90)).float()
                        anchor=teacher(x)
                    else:
                        mask=torch.zeros_like(val)
                        anchor=mu
                    idx.add_(1)
                    nxt=bank(key,idx)
                    cmd,u=actor.command(act,prev,nxt)
                    z,foot,force=advance(cmd)
                    rew,stop,near=rewards(z,nxt,foot,force,prev,u,idx,bank.lengths[key],last,near)
                    last=foot
                    batch.append((input_v,act,mu,val,rew,stop,anchor,mask))
                    prev=u
                    ids=stop.nonzero().flatten()
                    if len(ids):reset(ids,.38+.20*frac)
                ret=critic(privileged(obs(env.state(),bank(key,idx)[:,:348],prev),bank.lengths[key]-idx)).flatten()
                advantage=0.
                advs=[]
                for _,_,_,v,rew,stop,_,_ in reversed(batch):
                    advantage=rew-v+.978*(~stop)*(ret+.945*advantage)
                    ret=v
                    advs.append(advantage)
                adv=torch.cat(advs[::-1])
                X,A,M,V,W,D,T,F=[torch.cat(q) for q in zip(*batch)]
                returns=adv+V
                adv=(adv-adv.mean())/(adv.std()+1.e-6)
            kl=[]
            for epoch in range(4):
                for ids in torch.randperm(len(X),device=d).chunk(6):
                    x=X[ids]
                    m2=actor(x[:,:283])
                    diff=m2-M[ids]
                    k=diff.square().sum(-1)*(.5/(sd*sd))
                    logratio=((A[ids]-M[ids])*diff).sum(-1)/(sd*sd)-k
                    ratio1=logratio.clamp(-16,10).exp()
                    a=adv[ids]
                    loss=-torch.minimum(ratio1*a,ratio1.clamp(.8,1.2)*a).mean()
                    loss+=.0015*m2.square().mean()
                    if teacher_on:
                        divergence=(m2-T[ids]).square().sum(1)*(.5/(.10**2))
                        loss+=args.distill*(divergence*F[ids]).mean()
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
            if mean_kl>.025:lr=max(.000002,lr/1.45)
            elif mean_kl<.010:lr=min(.0018,lr*1.25)
            pa.param_groups[0]['lr']=lr
            if not np.isfinite(mean_kl):raise ValueError('Non-finite PPO update')
            torch.cuda.synchronize()
            timings.append(time.perf_counter()-t0)
    
            assert torch.isfinite(W).all()
            if it==1 or it%4==0 or it==args.rounds:
                emit('train',it,f'{it}/{args.rounds} 轮　KL {mean_kl:.4f}　回报 {float(W.mean()):.3f}',
                     reward=float(W.mean()),kl=mean_kl,lr=lr)
            if not args.perf and (it%args.check==0 or it==args.rounds or it==args.stop_after):
                check(it)
                priority=sampling(method,old,reference,rates(history),foundation)
                file=f'policy{it:04}.pt'
                torch.save(dict(**cfg,step=it,model=actor.state_dict(),critic=critic.state_dict(),
                              pa=pa.state_dict(),pc=pc.state_dict(),seen=seen,checkpoints=checkpoints,
                              timings=timings,rng=torch.cuda.get_rng_state()),folder/(file+'.tmp'))
                os.replace(folder/(file+'.tmp'),folder/file)
                save(folder/'latest.json',dict(file=file,sha256=digest(folder/file)))
                if args.stop_after==it<args.rounds:return False
                if it<args.rounds:reset(rows,.38+.20*frac)
        p=emit('perf' if args.perf else 'end',args.rounds,'已完成全量采样与更新')
        assert seen.sum()==n*24*args.rounds
        if method=='A':assert not seen[old].sum()
        save(folder/'result.json',dict(**p,timings=timings,checks=checkpoints,
             samples=dict(zip(keys,seen.tolist())),reset_probability=dict(zip(keys,priority.tolist()))))
        return True
    for arm in args.arms:
        if trial(arm) is False:return
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print('COMPLETE',args.job,flush=True)

def main():
    args=cli()
    job=RUN/args.job
    job.mkdir(exist_ok=args.resume)
    seq=len(list(job.glob('*.pid')))
    (job/f'kit{seq}.pid').write_text(str(os.getpid()))
    protocol=dict(config={k:v for k,v in vars(args).items() if k not in ('resume','stop_after')},
        files={f:digest(HERE/f) for f in ('bank44.py','train44.py','src/u44.py','eval44.py','src/parallel_h1.py','src/u42.py','src/u43.py','src/u41.py')},
        seal=digest(ROOT/args.pilot/'seal.json'),parent=HASH)
    if args.resume:assert read(job/'protocol.json')==protocol
    else:save(job/'protocol.json',protocol)
    event('note',args.job,f'启动 {args.job}，并行 {args.n:,}，每轮每环境 24 步，PPO 每轮 4 次遍历 × 6 个小批量')
    meter=Meter()
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        experiment(args,job,meter)
        rc=0
    except BaseException:traceback.print_exc()
    finally:
        try:meter.finish(job/f'gpu{seq}.json')
        finally:app.close(exit_code=rc)
    sys.exit(rc)
if __name__=='__main__':main()
