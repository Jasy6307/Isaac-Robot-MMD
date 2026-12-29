"""Recompute each frozen intervention from the recorded state on CPU.
Archives the per-step measurements used to compare support and balance.
"""
import sys,json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from balance43_probe import BASE, OUT, BLOCKS, REMOVALS, SWAPS
import balance43_features as feat
from balance43_com import dynamics, margin, norm, M
from dancefix_results import prepare_plan, FROZEN, score
from src.motion_library import geometry, digest
from src.robot import load

def read(f):
    return json.loads(f.read_text(encoding='utf8'))

def first(mask):
    return int(1+np.argmax(mask)) if mask.any() else None

def metrics(x,tr):
    s=tr['s1'][:,0].numpy()
    y=x[1:len(s)+1]
    q=np.abs(np.rad2deg(s[:,13:44]-y[:,18:49]))
    r=Rotation.from_quat(s[:,[4,5,6,3]]).as_matrix()
    state=np.column_stack([s[:,:3],r.reshape(len(s),9),s[:,7:]])
    com,v,xc=dynamics(state)
    rc,rv,rx=dynamics(y)
    f=tr['contact'][:,0,:,:,2].numpy().mean(1)
    soles=tr['sole'][:,0].numpy()
    plan=geometry(y)[2][...,2].min(-1)<.005
    lost=plan & (f<=5)
    arm=BLOCKS['U'][2:]
    err=100*norm(s[:,:2]-y[:,:2])
    pitch=np.rad2deg((tr['command_3_43_preview_test'][:,3]-tr['command_3_43_preview_test'][:,2]).numpy())
    rows=[]
    for i in range(len(s)):
        support=margin(soles[i],f[i]>5,xc[i])
        rows.append([round(float(t),5) if t is not None else None for t in (
            *f[i],err[i],support,norm(xc[i]-rx[i])*100,np.abs(np.rad2deg(s[i,44+np.array(arm)])).mean(),
            q[i,BLOCKS['U']].mean(),q[i,BLOCKS['H']+BLOCKS['A']+BLOCKS['W']].mean(),
            *pitch[i,[8,21,9,22]],*com[i,:2]*100,*v[i,:2]*100)])
    out=score(x,tr)
    out.update(missed2=[first(lost[:-1,j]&lost[1:,j]) for j in range(2)],
               first5=first(err>.05*100),first8_load_fraction=float(((f[:8]>5)&plan[:8]).sum()/plan[:8].sum()),
               first8_v_xy_error=float(norm(v[:8,:2]-rv[:8,:2]).mean()),
               first20_xy_cm=float(err[:20].mean()),first20_arm_deg=float(q[:20,arm].mean()),
               first20_leg_deg=float(q[:20,BLOCKS['H']+BLOCKS['A']].mean()),rows=rows)
    return out

@torch.no_grad()
def check(group):
    torch.set_num_threads(1)
    folder=OUT/group
    plan=read(folder/'result.json')
    script=Path(__file__).parent/'balance43_probe.py'
    assert digest(folder/script.name if (folder/script.name).exists() else script)==plan['script']
    if 'feature_script' in plan:
        script=Path(feat.__file__)
        assert digest(folder/script.name if (folder/script.name).exists() else script)==plan['feature_script']
    nets={}
    for v in ('U43','U3'):
        p,refs=prepare_plan(v,BASE)
        assert p==plan['sources'][v]
        nets[v]=FROZEN[v][0](Path(p['checkpoint']),'cpu')
    lim=torch.tensor([j['limits'] for j in load()['joints']])
    report=dict(source=digest(folder/'result.json'),script=digest(Path(__file__)),
                fields=['left_N','right_N','xy_cm','margin_cm','xcom_error_cm','arm_deg_s','neck_arm_deg',
                        'waist_leg_deg','knee_L_deg','knee_R_deg','ankle_L_deg','ankle_R_deg',
                        'com_x_cm','com_y_cm','v_x_cms','v_y_cms'],cases={},excluded=[])
    assert set(plan['cases'])==set(plan['rows'])
    for case,items in plan['rows'].items():
        # Two exploratory tilt variants used the opposite pitch convention; discarded
        # and rerun with the correct sign in the follow-up group.
        if group=='features' and case in ('tilt','both'):
            report['excluded'].append(case)
            continue
        row=report['cases'][case]={}
        for k,item in items.items():
            path=folder/(case+'_'+k+'.pt')
            meta,x,_=refs[k]
            assert digest(path)==item['sha'] and item['source']==meta['hash']
            tr=torch.load(path,map_location='cpu',weights_only=True)
            n=len(tr['s1'])
            assert n==item['steps'] and (n==180 or tr['term'][-1]) and not tr['term'][:-1].any()
            assert torch.equal(tr['term'][:,0],tr['s1'][:,0,2]<.70)
            ref=torch.from_numpy(x)
            src=tr['s'][0,0].numpy()
            quat=Rotation.from_matrix(x[0,3:12].reshape(3,3)).as_quat()[[3,0,1,2]]
            if src[3:7]@quat<0:quat=-quat
            np.testing.assert_allclose(src,np.r_[x[0,:3],quat,x[0,12:]],atol=1e-5,rtol=0)
            assert torch.allclose(tr['s'][1:],tr['s1'][:-1],atol=1e-5,rtol=0)
            clock=torch.zeros(1,dtype=torch.long)
            a43=nets['U43'].bind(ref,clock)
            a3=nets['U3'].bind(ref,clock)
            change=feat.bind(nets['U43'].actor,ref,clock,case) if case in feat.PROBES else None
            subset=sum([BLOCKS[b] for b in case],[]) if case in SWAPS+['UWHA'] else []
            expect=[]
            for t,s in enumerate(tr['s']):
                clock.fill_(t)
                r=ref[t+1:t+2]
                c,d=a3(s,r),a43(s,r)
                lead=r[:,18:49]+r[:,49:]*nets['U43'].actor.lead
                u=d.clone()
                if subset:u[:,subset]=c[:,subset]
                elif case=='holdArms':u[:,BLOCKS['U']]=ref[0,18:49][BLOCKS['U']]
                elif case in REMOVALS or case in feat.STOP:
                    idx=(REMOVALS|feat.STOP)[case]
                    u[:,idx]=lead[:,idx]
                elif change:
                    u=change(s,r)
                    assert torch.equal(u[:,BLOCKS['U']],d[:,BLOCKS['U']])
                else:assert case=='43'
                expect.append(torch.cat([c,d,lead,u],dim=0))
            expect=torch.stack(expect)
            err=float(abs(expect-tr['command_3_43_preview_test']).max())
            assert err<2e-5,(case,k,err)
            assert torch.allclose(expect[:,3].clamp(*lim.T),tr['target'][:,0],atol=2e-5,rtol=0)
            m=row[k]=metrics(x,tr)
            m['replay_max_rad']=err
            if case in ('43','native','UWHA'):
                v='U3' if case=='UWHA' else 'U43'
                old=torch.load(BASE/v/'clear'/(k+'.pt'),map_location='cpu',weights_only=True)
                m['identical_clear']=all(torch.equal(tr[z],old[z]) for z in ['s1','contact','target'])
                assert len(old['s1'])==n
        print(group,case,[row[k]['steps'] for k in sorted(row)],sum(min(120,i['steps']) for i in row.values()),
              sum(i['passed'] for i in row.values()),flush=True)
    (folder/'checked.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    for arg in sys.argv[1:]:check(arg)
