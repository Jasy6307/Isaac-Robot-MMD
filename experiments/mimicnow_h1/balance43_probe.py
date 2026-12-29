"""Frozen, single-environment interventions. Never save an actor or change an input.
U / W / H / A indicate neck & arms / waist / hips & knees / ankles supplied by U3.
The other joints are supplied by U4.3. Both actors see the actual hybrid state.
"""
from pathlib import Path
import argparse, itertools, json, os, traceback

ROOT=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
BASE=ROOT/'U43danceFix'
OUT=ROOT/'U43balance'
BLOCKS=dict(U=[3,4,*range(11,18),*range(24,31)],W=[0,1,2],H=[5,6,7,8,18,19,20,21],A=[9,10,22,23])
assert sorted(sum(BLOCKS.values(),[]))==list(range(31))
SWAPS=[''.join(c) for n in range(1,4) for c in itertools.combinations(BLOCKS,n)]
REMOVALS=dict(noAnkle=BLOCKS['A'],noPitch=[9,22],noRoll=[10,23],noHipKnee=BLOCKS['H'],
              noWaist=BLOCKS['W'],noResidual=BLOCKS['W']+BLOCKS['H']+BLOCKS['A'])
CASES=['43','UWHA','U','WHA','holdArms','A','H','W',*REMOVALS]+[s for s in SWAPS if s not in ('U','WHA','A','H','W')]

def write(f,x):
    f.write_text(json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8')

def probe(dest,cases,keys):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    import balance43_features as feature
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.motion_library import digest
    from dancefix_results import FROZEN,prepare_plan
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    versions=('U43','U3')
    plans={}
    net={}
    for v in versions:
        plans[v],refs=prepare_plan(v,BASE)
        net[v]=FROZEN[v][0](Path(plans[v]['checkpoint']),'cuda:0')
    pack=dict(sources=plans,blocks=BLOCKS,cases=cases,keys=keys,script=digest(Path(__file__)),rows={})
    if cases==['features']:
        cases=pack['cases']=feature.PROBES+list(feature.STOP)
    pack['feature_script']=digest(Path(feature.__file__))
    write(dest/'plan.json',pack)
    e=H1PhysX(1)
    for case in cases:
        row=pack['rows'][case]={}
        for key in keys:
            meta,x,_=refs[key]
            ref=torch.tensor(x,device=e.device)
            quat=Rotation.from_matrix(x[0,3:12].reshape(3,3)).as_quat()[[3,0,1,2]]
            e.initial[0]=torch.tensor(np.r_[x[0,:3],quat,x[0,12:]],device=e.device)
            # Same clear reset as the frozen comparison, followed by exact reinitialization.
            tmp=e.initial.clone()
            tmp[:,2]+=1.
            e.reset(states=tmp)
            release=e.step(ref[0:1,18:49]/e.scale,min_height=.70)
            assert float(release['contact'].abs().max())<1e-6
            a3=net['U3'].bind(ref,e.frame)
            a43=net['U43'].bind(ref,e.frame)
            intervention=feature.bind(net['U43'].actor,ref,e.frame,case) if case in feature.PROBES else None
            ticks=[]
            subset=sum([BLOCKS[b] for b in case],[]) if case in SWAPS+['UWHA'] else []
            def policy(s,r):
                q3=a3(s,r)
                q43=a43(s,r)
                preview=r[:,18:49]+r[:,49:]*net['U43'].actor.lead
                u=q43.clone()
                if subset:
                    u[:,subset]=q3[:,subset]
                elif case=='holdArms':
                    u[:,BLOCKS['U']]=ref[0,18:49][BLOCKS['U']]
                elif case in REMOVALS:
                    j=REMOVALS[case]
                    u[:,j]=preview[:,j]
                elif intervention:
                    u=intervention(s,r)
                    assert torch.equal(u[:,BLOCKS['U']],q43[:,BLOCKS['U']])
                    if case=='native':assert torch.equal(u,q43)
                elif case in feature.STOP:
                    j=feature.STOP[case]
                    u[:,j]=preview[:,j]
                elif case!='43':
                    raise ValueError(case)
                ticks.append(torch.stack([q3[0],q43[0],preview[0],u[0]]))
                return u
            path=dest/(case+'_'+key+'.pt')
            evaluate(e,policy,ref,3,path)
            tr=torch.load(path,weights_only=True,map_location='cpu')
            saved=torch.stack(ticks).cpu()
            tr['command_3_43_preview_test']=saved
            limit=e.limits.cpu()
            assert torch.allclose(saved[:,3].clamp(*limit.T),tr['target'][:,0],atol=1e-6,rtol=1e-6)
            s0=tr['s'][0].clone()
            if (s0[0,3:7]*e.initial[0,3:7].cpu()).sum()<0:s0[:,3:7]*=-1
            assert torch.allclose(s0,e.initial.cpu(),atol=1e-5,rtol=0)
            torch.save(tr,path)
            n=len(tr['s1'])
            assert n==180 or tr['term'][-1].item()
            row[key]=dict(steps=n,terminated=bool(tr['term'][-1].item()),sha=digest(path),
                          source=meta['hash'],mobile3=bool(net['U3'].mix))
        print('PROBE',case,[i['steps'] for i in row.values()],flush=True)
        write(dest/'progress.json',pack)
    for v in versions:
        assert prepare_plan(v,BASE)[0]==plans[v]
    assert digest(Path(__file__))==pack['script']
    write(dest/'result.json',pack)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--keys',nargs='+',default=['D01','D02','D03','D04'])
    p.add_argument('--cases',nargs='+',default=CASES)
    args=p.parse_args()
    assert args.name.isidentifier() and all(c.isalnum() for c in args.cases)
    dest=OUT/args.name
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    code=1
    try:
        probe(dest,args.cases,args.keys)
        code=0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)
if __name__=='__main__':
    main()
