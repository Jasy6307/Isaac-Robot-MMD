"""Independent control replay and matched reference/time comparisons for U4.3."""
import json,torch
from pathlib import Path
import numpy as np
from src.motion_library import geometry,digest
from src.robot import load
from src.u42 import foot_diagnostics,brake_mask
from src.u43 import U43

repo=Path(__file__).resolve().parents[2]
root=repo/'output/mimicnow_h1'
out=root/'U43eval'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def mean(arr):
    a=[x for x in arr if x is not None]
    return float(np.mean(a)) if a else None
def aggregate(rows):
    def total(k):return sum(v[k] for v in rows)
    def fraction(v,k):return total(v)/total(k) if total(k) else None
    return dict(count=len(rows),mean_slip=mean([v['close_contact_mps'] for v in rows]),
        pooled_slip=fraction('slip_sum','slip_samples'),over10=[v['id'] for v in rows if (v['close_contact_mps'] or 0)>.1],
        swing_frames=total('target_clear_foot_frames'),clear=total('actual_clear_in_swing'),
        clear_fraction=fraction('actual_clear_in_swing','target_clear_foot_frames'),
        swing_mae_m=mean([v['swing_height_mae_m'] for v in rows]),
        support=fraction('loaded_in_stance','target_stance_foot_frames'),
        foot_xy_m=mean([v['active_sole_error_xy_m'] for v in rows]),
        brake_error_mps=fraction('brake_sum','brake_frames'),braking=total('brake_frames'),
        brake_trials=sum(v['brake_frames']>0 for v in rows),
        hold_entry_mps=mean([v['hold_entry_mps'] for v in rows]))
def summary(b):
    return {name:aggregate([{**value,'id':k} for k,value in seq.items()]) for name,seq in b.items()}
def moving_samples(trace,steps):
    """Exclude the two-second hold. Keep each loaded, near-ground corner."""
    sole=trace['sole'][:steps,0].numpy()
    force=trace['contact'][:steps,0,:,:,2].mean(1).numpy()
    near=(sole[...,2]<.01)&(force[:,:,None]>5)
    valid=near[:-1]&near[1:]
    return np.linalg.norm(np.diff(sole[...,:2],axis=0),axis=-1)[valid]*30
def moving_summary(arrays):
    speeds=np.concatenate(arrays)
    return dict(samples=len(speeds),mean_mps=float(speeds.mean()),p95_mps=float(np.quantile(speeds,.95)),
                fast_fraction=float((speeds>.1).mean()),fast_samples=int((speeds>.1).sum()))
def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    dev='cuda:0' if torch.cuda.is_available() else 'cpu'
    result=read(out/'result.json')
    old=read(out/'baseline.json')
    frozen=read(root/'U43/freeze.json')
    assert result['sha256']==frozen['sha256']==digest(Path(result['checkpoint']))
    assert old['sha256']==digest(root/'U42/U4.2.pt')
    assert all(digest(repo/p)==h for p,h in frozen['inference_files'].items())
    actor=U43(Path(result['checkpoint']),dev)
    js=load()['joints']
    limits=torch.tensor([j['limits'] for j in js],device=dev)
    scale=torch.tensor([j['effort']/j['kp'] for j in js],device=dev)
    report=dict(sha256=result['sha256'],device=dev)
    for group,letters in [('dev','CSDNEP'),('new','HK'),('extra','AB')]:
        ids=[k for k in result['metrics'] if k[0] in letters]
        per={}
        folder=root/(result['refs_folder'] if group=='dev' else 'U43extra' if group=='extra' else 'U43blind')
        paired={'U42':{},'U43':{}}
        allrows={'U42':{},'U43':{}}
        both={'U42':{},'U43':{}}
        moving={'U42':[],'U43':[]}
        for k in ids:
            m=result['metrics'][k]
            baseline=old['metrics'][k]
            current=out/(k+'.pt')
            prev=out/'baseline'/(k+'.pt')
            tr=torch.load(current,map_location='cpu',weights_only=True)
            oldtr=torch.load(prev,map_location='cpu',weights_only=True)
            f=folder/(k+'.npz')
            assert digest(f)==m['ref_hash']==baseline['ref_hash']
            x=np.load(f)['x']
            n=min(len(tr['s1']),len(oldtr['s1']))
            assert torch.allclose(tr['s'][0],oldtr['s'][0],atol=1.e-5)
            ref=geometry(x)[2]
            for tag,trace,v in [('U42',oldtr,baseline),('U43',tr,m)]:
                pfx={name:t[:n] for name,t in trace.items()}
                paired[tag][k]=foot_diagnostics(pfx,x,ref)
                moving[tag].append(moving_samples(pfx,m['active_steps']))
                allrows[tag][k]=v
                if m['passed'] and baseline['passed']:both[tag][k]=v
            assert paired['U42'][k]['target_clear_foot_frames']==paired['U43'][k]['target_clear_foot_frames']
            assert paired['U42'][k]['brake_frames']==paired['U43'][k]['brake_frames']
            clock=torch.zeros(1,dtype=torch.long,device=dev)
            r=torch.tensor(x,device=dev)
            act=actor.bind(r,clock)
            pred=[]
            for i,s in enumerate(tr['s'].to(dev)):
                t=act(s,r[i+1:i+2])
                pred.append((t/scale*scale).clamp(limits[:,0],limits[:,1]))
                clock.add_(1)
            diff=float((torch.stack(pred).cpu()-tr['target']).abs().max())
            assert diff<5.e-5,(k,diff)
            per[k]=dict(frames=n,replay_error_rad=diff,**{t:paired[t][k] for t in paired})
        report[group]=dict(measured=summary(allrows),paired=summary(paired),both_passed=summary(both),
                           active_paired={tag:moving_summary(samples) for tag,samples in moving.items()},items=per)
        print(group,'replayed',len(per),'max',max(i['replay_error_rad'] for i in per.values()))
        print('matched',json.dumps(report[group]['paired']))
    (out/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    with torch.no_grad():run()
