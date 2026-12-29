"""Optional U4.4.4b focus continuation. No new clips; retain optimizer state and original teacher."""
import argparse, os, time, sys, traceback
from unittest.mock import patch
import numpy as np
from bank44 import ROOT,HERE,read,save,digest
from bank444 import GROUPS,load
from dash444 import event
from eval443 import MODEL,CHECKPOINT,frozen
from src.d20_monitor import Meter

U=ROOT/'U444'
from train444 import scores,protocol as base_protocol

def previous(job):
    assert job.isidentifier()
    prev=U/job
    audit=read(prev/'audit.json')
    file=prev/f"policy{audit['step']:04}.pt"
    assert audit['verified'] and not audit['gate'] and audit['parent']==MODEL
    assert digest(file)==audit['sha256'] and digest(prev/'protocol.json')==audit['protocol']
    assert audit['bank']==digest(U/'bank/training.json')
    assert all(digest(HERE/k)==h for k,h in read(prev/'protocol.json')['dependencies'].items())
    assert digest(prev/f"check{audit['step']:04}.json")==audit['stamps'][str(audit['step'])]['check']
    return file,audit

def protocol(args):
    data=base_protocol(args)
    file,audit=previous(args.resume)
    data['dependencies']['focus444.py']=digest(HERE/'focus444.py')
    data.update(resume_checkpoint=str(file),resume_sha256=audit['sha256'],
                resume_audit=digest(file.parent/'audit.json'))
    return data

def train(args,folder,meter):
    import torch,eval44
    from src import u44
    from src.u444 import initialize,obs,errors,TWIST,NOBS,NA
    from src.parallel_h1 import ParallelH1
    from src.u42 import FootSensors
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(args.seed)
    n=args.n
    env=ParallelH1(n)
    assert env.substeps==4 and abs(env.dt*120-1)<1.e-7
    advance=FootSensors(env).advance
    d=env.device
    bank,meta=load(d)
    keys=list(meta)
    rows=torch.arange(n,device=d)
    protect=torch.tensor([v['teacher'] for v in meta.values()],device=d)
    native=torch.tensor([v['native_steps'] for v in meta.values()],device=d)
    actor,critic,teacher=initialize(d)
    file,proof=previous(args.resume)
    state=torch.load(file,map_location='cpu',weights_only=True)
    actor.load_state_dict(state['model'])
    critic.load_state_dict(state['critic'])
    assert actor.gain.item()==1 and state['step']==proof['step']
    assert all(torch.equal(v.cpu(),state['model'][k]) for k,v in actor.state_dict().items())
    diff=0.
    lr=args.lr
    pa=torch.optim.Adam(actor.parameters(),lr=lr,fused=True)
    pc=torch.optim.Adam(critic.parameters(),lr=.00045,fused=True)
    pa.load_state_dict(state['pa'])
    pc.load_state_dict(state['pc'])
    assert pa.param_groups[0]['lr']==lr
    previous_updates=state.get('previous_updates',0)+state['step']*24
    config=dict(resume_sha256=proof['sha256'],previous_updates=previous_updates,schema='u444.1',nobs=NOBS,parent=MODEL,run=args.job,init_diff=diff,
                actor_params=sum(p.numel() for p in actor.parameters()),n=n,step_size=n*24,
                seed=args.seed,protocol=digest(folder/'protocol.json'))
    save(folder/'config.json',config)
    baseline=read(ROOT/'U443/eval/summary.json')['items']
    history=read(file.parent/f"check{proof['step']:04}.json")
    checks={}
    seen=torch.zeros(len(keys)*3,dtype=torch.long,device=d)
    key=rows*0
    idx=key.clone()
    last=torch.zeros(n,2,4,3,device=d)
    near=torch.zeros(n,2,4,device=d,dtype=torch.bool)
    prev=torch.zeros(n,NA,device=d)
    timings=[]
    streak=0
    def sampling():
        weights=np.zeros(len(keys))
        for j,g in enumerate(GROUPS):
            ids=[i for i,k in enumerate(keys) if meta[k]['group']==g]
            base=np.ones(len(ids))
            for a,i in enumerate(ids):
                k=keys[i]
                if k in history:
                    v=history[k]
                    if g=='old':
                        base[a]+=6*max(0.,baseline[k]['pass_rate']-v['pass_rate'])
                    else:
                        base[a]+=(1-v['pass_rate'])*(4.+1.5*v['steps']/v['planned'])
                if g=='old' and k in ['old_A01','old_R09']:base[a]+=1.
            weights[ids]=(.20,.56,.01,.01,.01,.21)[j]*base/base.sum()
        assert abs(weights.sum()-1)<1.e-5
        return torch.tensor(weights,device=d,dtype=torch.float32)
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
        env.reset(ids=ids,states=bank(k,t)[:,80:155])
    def check(it):
        nonlocal history,streak
        event(args.job,it,'整段复测中，包含原生、制动和末帧保持')
        torch.set_float32_matmul_precision('highest')
        with patch.object(eval44,'obs',obs):
            history=eval44.evaluate(env,actor,bank,meta)
        torch.backends.cuda.matmul.allow_tf32=True
        stats=scores(history,baseline)
        if it>=24 and stats['gate']:streak+=1
        else:streak=0
        checks[str(it)]=stats
        save(folder/f'check{it:04}.json',history)
        file=folder/f'policy{it:04}.pt'
        torch.save(dict(**config,step=it,model=actor.state_dict(),critic=critic.state_dict(),
            pa=pa.state_dict(),pc=pc.state_dict(),rng=torch.cuda.get_rng_state(),seen=seen,
            checks=checks,timings=timings),file)
        save(folder/f'stamp{it:04}.json',dict(file=str(file),sha256=digest(file),
            check=digest(folder/f'check{it:04}.json'),stats=stats,streak=streak))
        event(args.job,it,f"旧版 {stats['old']}/87，正向遗忘 {stats['forgot']:.2%}，新版 {stats['fix']}/87，先导 {stats['new']}/24，连续达标 {streak} 次",**stats)
    event(args.job,0,f'从 {args.resume} 第 {proof["step"]} 轮恢复 L 及两个 Adam，冻结教师保护 {int(protect.sum())} 条')
    torch.cuda.set_rng_state(state['rng'])
    del state
    with patch.object(u44,'errors',errors):
        for it in range(1,args.rounds+1):
            torch.cuda.synchronize()
            start=time.perf_counter()
            gain=1.
            sd=.062
            if (it-1)%args.check==0:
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
                    anchor=teacher(x[:,:283])
                    mask=protect[key].float()
                    idx.add_(1)
                    nxt=bank(key,idx)
                    cmd,u=actor.command(a,prev,nxt)
                    z,foot,force=advance(cmd)
                    rew,stop,near=u44.rewards(z,nxt,foot,force,prev,u,idx,bank.lengths[key],last,near)
                    # Scoring uses world horizontal error even when the target pelvis is inclined.
                    remaining=bank.lengths[key]-idx
                    pos=z[:,:2]-nxt[:,:2]
                    vel=z[:,7:9]-nxt[:,12:14]
                    stopxy=(pos+.23*vel).square().sum(-1)
                    rew+=(remaining<60)*(.8/(1.+vel.square().sum(-1)/.0036)+.8/(1.+pos.square().sum(-1)/.0025))
                    rew+=((remaining>=60)&(remaining<72))*(.85/(1.+stopxy/.0064))
                    last=foot
                    batch.append((raw,a,mu,v,rew,stop,anchor,mask))
                    prev=u
                    ids=stop.nonzero().flatten()
                    if len(ids):reset(ids)
                x=obs(env.state(),bank(key,idx)[:,:348],prev)
                ret=critic(actor.adapt(u44.privileged(x,bank.lengths[key]-idx))).flatten()
                advantage=0.
                advs=[]
                for _,_,_,v,r,done,_,_ in reversed(batch):
                    advantage=r-v+.978*(~done)*(ret+.945*advantage)
                    ret=v
                    advs.append(advantage)
                adv=torch.cat(advs[::-1])
                X,A,M,V,W,D,T,F=[torch.cat(col) for col in zip(*batch)]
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
                    divergence=(m-T[ids]).square().sum(1)*50.
                    loss+=.0015*m.square().mean()+args.distill*(divergence*F[ids]).mean()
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
            assert sum(count)==n*24 and int(seen.sum())==it*n*24
            gpu=meter.report()
            with (folder/'coverage.jsonl').open('a') as f:
                import json
                f.write(json.dumps(dict(step=it,slots=samples.tolist()))+'\n')
            rate=round(n*24*it/sum(timings))
            event(args.job,it,f'更新 {it}/{args.rounds} 轮　KL {mean_kl:.4f}　回报 {float(W.mean()):.3f}　{rate:,} 步/秒',
                sec=timings[-1],n=n,reward=float(W.mean()),kl=mean_kl,lr=lr,sd=sd,total=it*n*24,
                sps=rate,samples=count,gain=gain,teacher=int(F.sum()),**gpu)
            del X,A,M,V,W,D,T,F,x,returns,adv
            if gpu['min_free_mib']<850:raise RuntimeError('GPU memory margin exhausted')
            if it%args.check==0 or it==args.rounds:
                check(it)
                if streak>=2:break
    assert protocol(args)==read(folder/'protocol.json')
    save(folder/'result.json',dict(**config,rounds=it,timings=timings,sps=rate,checks=checks,
        gate=streak>=2,seconds=sum(timings),samples=dict(zip(keys,seen.reshape(-1,3).tolist())),**meter.report()))
    event(args.job,it,'连续两次达到训练门槛，等待锁定复核' if streak>=2 else '训练预算用尽，检查逐项进退')
    print('COMPLETE',args.job,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('job')
    p.add_argument('--n',type=int,default=22016)
    p.add_argument('--seed',type=int,default=4441)
    p.add_argument('--resume',default='adapt')
    p.add_argument('--rounds',type=int,default=216)
    p.add_argument('--distill',type=float,default=.27)
    p.add_argument('--check',type=int,default=18)
    args=p.parse_args()
    assert args.job.isidentifier() and args.n>=270 and args.check>=1
    import torch
    path,_=previous(args.resume)
    args.lr=torch.load(path,map_location='cpu',weights_only=True)['pa']['param_groups'][0]['lr']
    folder=U/args.job
    folder.mkdir(exist_ok=False)
    (folder/'pid.txt').write_text(str(os.getpid()))
    save(folder/'protocol.json',protocol(args))
    event(args.job,0,f'初始化 Isaac Sim · L · {args.n:,} 并行 · 初始学习率 {args.lr:.6f}')
    meter=Meter()
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        train(args,folder,meter)
        rc=0
    except BaseException:
        traceback.print_exc()
    finally:
        try:meter.finish(folder/'gpu.json')
        finally:app.close(exit_code=rc)
    sys.exit(rc)
if __name__=='__main__':main()
