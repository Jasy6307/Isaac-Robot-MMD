"""U4.4.4d paired 4+2s regression using the standard U4.3.2 dance wrapper."""
from eval444d import U,protocol,save,digest,Path,os,traceback,patch
import dance442b as runner
import dance44_check as prior
OUT=U/'dance'
def run():
    import torch
    from src import u44,u432,u444
    from dance432_audit import paired
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    _,refs,base,history=prior.history()
    env=runner.environment()
    traces={}
    with patch.object(u44,'U44',u444.U444),patch.object(u432,'obs',u444.obs):
        for name in ['before','final']:
            dest=OUT/name
            dest.mkdir()
            p=protocol(name)
            plan=dict(version=name,sha256=p['model'],best=dict(file=p['checkpoint'],weights=p['model']),
                wrapper='U432 guarded U444, wide mask and Balance',order=prior.ORDER,script=digest(Path(__file__)))
            save(dest/'plan.json',plan)
            hashes=runner.trial(env,plan,refs,dest)
            result=runner.audit(dest,plan,refs,base,history,hashes)
            assert protocol(name)==p
            save(dest/'results.json',result)
            traces[name]={k:torch.load(dest/(k+'.pt'),map_location='cpu',weights_only=True) for k in prior.ORDER}
            print('VERIFIED',name,result['candidate']['passed'],result['candidate']['active_steps'])
    save(OUT/'paired.json',paired(refs,traces))
if __name__=='__main__':
    OUT.mkdir()
    (OUT/'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    code=1
    try:run();code=0
    except Exception:traceback.print_exc()
    finally:app.close(exit_code=code)
