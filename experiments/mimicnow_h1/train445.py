"""U4.4.5 staged PPO. Each stage compares complete motions on identical origins."""
import os,time,traceback,sys,json,copy
from unittest.mock import patch
import numpy as np
from bank44 import ROOT,HERE,read,save,digest,features,Bank
from bank443 import training
from src.d20_monitor import Meter
from eval444 import frozen
U=ROOT/'U445'
def log(msg):
    print(time.strftime('%H:%M:%S'),msg,flush=True)
    with (U/'events.txt').open('a',encoding='utf8') as f:f.write(time.strftime('%H:%M:%S')+'  '+msg+'\n')
    text=(U/'events.txt').read_text(encoding='utf8')
    (U/'dashboard.html').write_text('<meta charset=utf-8><meta http-equiv=refresh content=10><style>body{margin:5%;background:#102038;color:#b4e6ef;font:17px/1.7 system-ui}div{white-space:pre-wrap}</style><h1>爱音 H1 · U4.4.5</h1><p>22,016 并行 · 120/30 Hz · 动态平衡 · 327 + 87</p><div>'+'\n'.join(text.splitlines()[::-1])+'</div>',encoding='utf8')
def stages():
    lib={k:(m,x) for k,m,x in training()}
    keep=[k for k,(m,x) in lib.items() if m['group']=='retained']
    pilot=[k for k,(m,x) in lib.items() if m['pilot']]
    pools={}
    for k,(m,x) in lib.items():
        if k not in keep+pilot:pools.setdefault(m['category'],[]).append(k)
    rng=np.random.default_rng(4443)
    for p in pools.values():rng.shuffle(p)
    order=pilot.copy()
    while len(order)<240:
        for p in pools.values():
            if p:order.append(p.pop())
    assert len(keep)==87 and len(pilot)==24 and len(set(order))==240
    plan=read(ROOT/'U443/eval_plan.json')
    old={}
    for k in keep:
        r=plan['old_'+k]
        from eval443 import reference
        old[k]=reference(r)
    blocks={k:features(x) for k,(m,x) in lib.items()}
    for size,prior in [(80,24),(160,80),(240,160)]:
        meta={};data=[]
        for g,ids in [('old',keep),('fix',keep),('pilot',pilot),('seen',order[24:prior]),('added',order[prior:size])]:
            for k in ids:
                m,x=lib[k]
                name=('old_' if g=='old' else 'fix_' if g=='fix' else 'new_')+k
                meta[name]=dict(name=m['name'],group=g,native_steps=len(old[k])-61 if g=='old' else m['native_steps'],hash=plan[name]['ref_hash'])
                data.append(features(old[k]) if g=='old' else blocks[k])
        yield size,meta,data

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
    actor,critic,_=initialize(d)
    state=torch.load(file,map_location='cpu',weights_only=True)
    actor.load_state_dict(state['model']);critic.load_state_dict(state['critic'])
    teacher=copy.deepcopy(actor).requires_grad_(False).eval()
    start=U/'240/policy0024.pt'
    assert digest(start)=='8244d6779ac788d83f08e93ebd94e8db864f83ba6e76720ea530a01a49427b1e'
    state=torch.load(start,map_location='cpu',weights_only=True)
    assert state['resume_sha256']==digest(file)
    actor.load_state_dict(state['model']);critic.load_state_dict(state['critic'])
    upper=torch.tensor([*range(49,52),*range(60,67),*range(73,80)],device=d)
    pa=torch.optim.Adam(actor.parameters(),fused=True)
    pc=torch.optim.Adam(critic.parameters(),fused=True)
    pa.load_state_dict(state['pa']);pc.load_state_dict(state['pc'])
    lr=pa.param_groups[0]['lr']
    config=dict(schema='u444.1',nobs=NOBS,parent=state['parent'],resume_sha256=digest(file),size=size)
    save(folder/'meta.json',meta)
    torch.cuda.set_rng_state(state['rng'])
    def evaluate():
        torch.set_float32_matmul_precision('highest')
        with patch.object(eval44,'obs',obs): result=eval44.evaluate(env,actor,bank,meta)
        torch.backends.cuda.matmul.allow_tf32=True
        return result
    def score(items):
        def passed(g):return sum(v['pass_rate']>=.5 for v in items.values() if v['group']==g)
        drop=lambda which:float(np.mean([max(0.,baseline[k]['pass_rate']-v['pass_rate']) for k,v in items.items() if v['group'] in which]))
        new=[v for v in items.values() if v['group']!='old']
        return dict(old=passed('old'),fix=passed('fix'),pilot=passed('pilot'),added=passed('added'),
          total=sum(v['pass_rate']>=.5 for v in new),drop=drop(['old']),forget=drop(['fix','pilot','seen','added']),
          rate=float(np.mean([v['pass_rate'] for v in new])))
    def report(it,r):
        log(f"{size} 组 第 {it} 轮｜旧版 {r['old']}/87　新版既有 {r['fix']}/87　先导 {r['pilot']}/24　本批 {r['added']}　新版合计 {r['total']}/{87+size}　旧版遗忘 {r['drop']:.2%}　已练新版遗忘 {r['forget']:.2%}")
    baseline=read(U/'240/check0000.json')
    history=read(U/'240/check0024.json')
    assert read(U/'240/meta.json')==meta and list(history)==keys
    config['resume_sha256']=digest(start)
    config['base_sha256']=digest(file)
    report(24,score(history))
    protect=torch.tensor([v['pass_rate']>=.5 for v in history.values()],device=d)
    best=None
    def sampling():
        weights=np.zeros(len(keys))
        mass=dict(old=.16,fix=.16,pilot=.08,seen=.34,added=.26)
        for g,p in mass.items():
            if not p:continue
            ids=[i for i,k in enumerate(keys) if meta[k]['group']==g]
            w=np.array([1+6*(1-history[keys[i]]['pass_rate'])+14*max(0,baseline[keys[i]]['pass_rate']-history[keys[i]]['pass_rate']) for i in ids])
            w*=np.array([1.6 if meta[keys[i]]['name'].split()[0] in ('高速移动','转向','后退侧移','行进摆臂','持续单脚支撑') else 1. for i in ids])
            weights[ids]=p*w/w.sum()
        return torch.tensor(weights,device=d,dtype=torch.float32)
    checks={}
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
        for it in range(25,144+1):
            torch.cuda.synchronize()
            start=time.perf_counter()
            gain=1.
            sd=.062
            if (it-1)%24==0:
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
                    anchor=teacher(x)
                    mask=protect[key].float()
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
                    loss+=.0015*m.square().mean()+.24*(divergence*F[ids]).mean()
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
            assert sum(count)==n*24 and int(seen.sum())==(it-24)*n*24
            gpu=meter.report()
            with (folder/'coverage.jsonl').open('a') as f:
                import json
                f.write(json.dumps(dict(step=it,slots=samples.tolist()))+'\n')
            rate=round(n*24*(it-24)/sum(timings))
            if it%4==0 or it==1:log(f"{size} 组 PPO {it} 轮　{rate:,} 步/秒　KL {mean_kl:.4f}　最低余量 {gpu['free_pct']}%")
            del X,A,M,V,W,D,T,F,x,returns,adv
            if gpu['min_free_mib']<850:raise RuntimeError('GPU margin')
            if it%24==0:
                history=evaluate()
                stats=score(history);report(it,stats)
                save(folder/f'check{it:04}.json',history)
                path=folder/f'policy{it:04}.pt'
                torch.save(dict(**config,step=it,model=actor.state_dict(),critic=critic.state_dict(),pa=pa.state_dict(),pc=pc.state_dict(),rng=torch.cuda.get_rng_state()),path)
                checks[str(it)]=dict(stats,file=str(path),sha256=digest(path))
                ok=stats['old']>=86 and stats['drop']<=.01 and stats['fix']>=83 and stats['pilot']>=22 and stats['forget']<=.012 and stats['total']>=276
                rank=(ok,stats['total'],stats['rate']-stats['forget'])
                if best is None or rank>best[0]:best=(rank,it)
                if it>=96 and best[0][0] and best[0][1]>=305:break
    assert int(seen.sum())==(it-24)*24*n
    selected=checks[str(best[1])]
    save(folder/'result.json',dict(**config,checks=checks,selected=selected,gate=best[0][0],rounds=it,sps=rate,timings=timings,**meter.report()))
    log(f"{size} 组验收完成，选择第 {best[1]} 轮，保护条件 {best[0][0]}")
    return selected

def main():
    (U/'resume').mkdir()
    (U/'resume/pid.txt').write_text(str(os.getpid()))
    lock=read(ROOT/'U444c/locked.json')
    assert digest(HERE/'train444c.py')==lock['script']
    log('初始化 Isaac Sim')
    meter=Meter()
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        import torch
        from pathlib import Path
        from src.parallel_h1 import ParallelH1
        torch.set_num_threads(2)
        env=ParallelH1(22016)
        assert env.substeps==4 and abs(env.dt*120-1)<1e-7
        file=Path(lock['file'])
        assert digest(file)==lock['sha256']=='d53791f703d232b4ba163011624c04d067762f47161c1f7fd9504ae306fce52c'
        for size,meta,data in stages():
            if size!=240:continue
            folder=U/'resume'
            log(f'开始 {size} 条阶段，先复测起始权重')
            pick=train(env,folder,meter,file,meta,data,size)
            file=Path(pick['file'])
            assert digest(file)==pick['sha256']
            torch.cuda.empty_cache()
        assert read(folder/'result.json')['gate']
        save(U/'locked.json',dict(**pick,script=digest(HERE/'train445.py')))
        rc=0
    except BaseException:traceback.print_exc()
    finally:
        meter.finish(U/'gpu.json');app.close(exit_code=rc)
if __name__=='__main__':main()
