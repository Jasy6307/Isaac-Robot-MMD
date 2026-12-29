"""Matched 2 x 2 source-channel diagnostic, restricted to the prespecified training pilot."""
from prep443 import U,read,digest,save,batch,np,sys,os
from unittest.mock import patch
OUT=U/'factor'
def make(pair):
    k,d,mode,channel=pair
    import orient443,retarget443
    normal=orient443.extract
    def extract(row):
        o=normal(row)
        o['twist_valid' if channel=='tilt' else 'tilt_valid'][:]=False
        return o
    with patch.object(orient443,'extract',extract):
        arr,m=retarget443.build(k,d,mode)
    path=OUT/(channel+'_'+k+'.npz')
    with path.open('xb') as f:np.savez(f,**arr)
    save(path.with_suffix('.json'),dict(ref_hash=digest(path),**m))
    return k,channel,m['qa']['warnings'] or 'ok'
def rollout(keys,lib):
    import eval44,torch
    from eval443 import pack,MODEL,CHECKPOINT,WIDTH,REPS
    from src.parallel_h1 import ParallelH1
    from src.u44 import U44
    assert digest(CHECKPOINT)==MODEL
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    env=ParallelH1(WIDTH*REPS)
    assert np.array_equal(env.origins.cpu().numpy(),np.array(read(U/'probes/results.json')['origins'],dtype='f'))
    model=U44(CHECKPOINT,env.device).actor
    results={};inputs={}
    for condition in ('base','tilt','twist','both'):
        page={i:k for i,k in enumerate(keys)}
        plan={}
        for k in keys:
            if condition=='base':f=U/'control'/(k+'.npz')
            elif condition=='both':f=U/'library'/(k+'.npz')
            else:f=OUT/(condition+'_'+k+'.npz')
            m=lib[k] if condition=='both' else read(f.with_suffix('.json'))
            plan[k]=dict(path=str(f),name=k,group=condition,ref_hash=m['ref_hash'],warnings=m['qa']['warnings'])
        bank,meta=pack(page,plan,env.device)
        rows=eval44.evaluate(env,model,bank,meta)
        assert bank.lengths.shape==(WIDTH,)
        results[condition]={k:rows[k] for k in keys}
        inputs[condition]=plan
        print(condition,'qa',sum(not x['warnings'] for x in plan.values()),'majority',sum(rows[k]['pass_rate']>=.5 for k in keys),'ratio',np.mean([rows[k]['pass_rate'] for k in keys]),flush=True)
    assert all(len({results[c][k]['planned'] for c in results})==1 for k in keys)
    save(OUT/'results.json',dict(model=MODEL,script=digest(__file_path()),inputs=inputs,results=results))
def __file_path():
    from pathlib import Path
    return Path(__file__)
if __name__=='__main__':
    lib=read(U/'library/manifest.json')
    data=read(U/'sources.json')
    keys=[k for k in lib if lib[k]['pilot']]
    assert len(keys)==24 and all(lib[k]['group']=='train' and lib[k]['method'] in ('r0','r3') for k in keys)
    if '--prepare' in sys.argv:
        OUT.mkdir(exist_ok=False)
        batch(make,[(k,data[k],int(lib[k]['method'][1:]),channel) for k in keys for channel in ('tilt','twist')],5)
    else:
        (OUT/'pid.txt').write_text(str(os.getpid()))
        from isaaclab.app import AppLauncher
        app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
        status=1
        try:rollout(keys,lib);status=0
        except Exception:
            import traceback
            traceback.print_exc()
        finally:app.close(exit_code=status)
