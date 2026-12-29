"""Matched-origin rollouts, no reset or padding counted after a terminal transition."""
import torch
import numpy as np
from pathlib import Path
from src.u41 import obs,NA
from src.u42 import FootSensors
from bank44 import Bank,features,source,create,read,save,RUN,digest

def library(pilot,held,d,folder):
    refs,meta=source(pilot,held)
    p=folder/'cache'
    if not p.exists():
        create(p,[features(x) for x in refs])
        save(p/'clips.json',meta)
    else:assert list(read(p/'clips.json').items())==list(meta.items())
    bank=Bank.load(p,d)
    assert bank.lengths.tolist()==[m['steps']+60 for m in meta.values()]
    return bank,meta

def groups(items,base=None):
    out={}
    for group in ('old','new','blind','test'):
        keys=[k for k,v in items.items() if v['group']==group]
        if not keys:continue
        out[group]=float(np.mean([items[k]['pass_rate'] for k in keys]))
        out[group+'_steps']=float(np.mean([items[k]['steps']/items[k]['planned'] for k in keys]))
        if base and group=='old':
            out['forgot']=float(np.mean([max(0.,base[k]['pass_rate']-items[k]['pass_rate']) for k in keys]))
            out['lost']=[k for k in keys if base[k]['pass_rate']>=.5>items[k]['pass_rate']]
    return out

@torch.inference_mode()
def evaluate(env,actor,bank,meta,keep=None,dir=None):
    advance=FootSensors(env).advance
    device=env.device
    count=env.count
    m=len(meta)
    if count<m:raise ValueError('Use paged validation for more clips than environments')
    reps=count//m
    take=m*reps
    g=torch.arange(count,device=device)%m
    length=bank.lengths[g]
    # One elevated step to invalidate all stale contact manifolds.
    init=bank(g,0)[:,80:155].contiguous()
    high=init.clone()
    high[:,2]+=1.5
    env.reset(states=high)
    advance(init[:,13:44])
    env.reset(states=init)
    z=env.state()
    prev=z.new_zeros(count,NA)
    rows=[]
    shots=[]
    ids=[] if not keep else [list(meta).index(k) for k in keep]
    target=bank(g,0)
    for i in range(1,int(length.max())+1):
        row=target
        target=bank(g,length.clamp_max(i))
        cmd,prev=actor.command(actor(obs(z,row[:,:348],prev)),prev,target)
        z,sole,force=advance(cmd)
        if ids:
            xyz=env.robot.get_link_transforms()[ids].clone()
            xyz[:,:,:3]-=env.origins[ids,None]
            shots.append(xyz)
        delta=(z[:,:2]-target[:,:2]).norm(dim=1)
        speed=z[:,7:9].norm(dim=1)
        error=(z[:,13:44]-target[:,18:49]).abs().mean(dim=1).rad2deg()
        stop=(z[:,2]<torch.minimum(target[:,2]-.20,z.new_full((count,),.70)))
        rows.append(torch.stack((delta,error,speed,stop.float(),force[:,0],force[:,1],z[:,2]),-1)[:take])
    trajectory=torch.stack(rows).reshape(len(rows),reps,m,-1).cpu().numpy()
    if ids:poses=torch.stack(shots).cpu().numpy()
    lengths=bank.lengths.tolist()
    items={}
    for j,(key,info) in enumerate(meta.items()):
        L=lengths[j]
        arr=trajectory[:L,:,j]
        assert np.isfinite(arr).all()
        stop=arr[:,:,3]>0
        dead=stop.any(axis=0)
        steps=np.where(dead,stop.argmax(axis=0)+1,L)
        ok=np.arange(L)[:,None]<steps
        av=(arr[:,:,:2]*ok[:,:,None]).astype(float).sum(0)/steps[:,None]
        hold=arr[-60:,:,2].mean(0)
        end=arr[-1,:,0]
        p95=np.quantile(arr[:,:,0],.95,axis=0)
        passed=(~dead)&(av[:,0]<=.15)&(av[:,1]<=10)&(p95<=.30)&(hold<=.05)&(end<=.05)
        stat=dict(group=info['group'],name=info['name'],planned=L,steps=float(steps.mean()),
                  pass_rate=float(passed.mean()),completed=float((~dead).mean()),reps=reps,
                  xy=float(av[:,0].mean()),q=float(av[:,1].mean()),at_origin=bool(passed[0]))
        items[key]=stat
        if dir:
            stat['outcomes']=passed.astype(int).tolist()
            stat['durations']=steps.tolist()
        if j in ids:
            n=int(steps[0])
            a=arr[:n,0]
            path=dir/(key+'.npz')
            np.savez(path,poses=poses[:n,ids.index(j)],names=np.array(env.links),xy=a[:,0],q=a[:,1],force=a[:,4:6],
                     height=a[:,6],origin=env.origins[j].cpu().numpy())
            fail=[]
            if dead[0]:fail.append('termination')
            if av[0,0]>.15 or av[0,1]>10 or np.quantile(a[:,0],.95)>.30:fail.append('tracking')
            if not dead[0] and (hold[0]>.05 or end[0]>.05):fail.append('finish')
            assert bool(passed[0])==(not fail)
            stat['movie']=dict(steps=n,planned=L,passed=bool(passed[0]),fail=fail,
                q_deg=float(av[0,1]),xy_m=float(av[0,0]),sha256=digest(path))
    return items
