"""Independent 120-round replay. Recreate the simulator, never write to the main run."""
import train451 as h
from train451 import ROOT,read,digest,save,HERE,Path,os,traceback

if __name__=='__main__':
    main=h.U
    assert read(main/'locked.json')['script']==digest(HERE/'train451.py')
    h.U=main/'repeat600'
    h.U.mkdir()
    (h.U/'pid.txt').write_text(str(os.getpid()))
    h.END=600
    h.log('独立复测 C 480 → 600')
    meter=h.Meter()
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        import torch
        from src.parallel_h1 import ParallelH1
        torch.set_num_threads(2)
        env=ParallelH1(22016)
        assert env.substeps==4 and abs(env.dt*120-1)<1.e-7
        meta,data=h.load_bank(h.DEFAULT)
        h.train(env,h.U,meter,None,meta,data,'C')
        rc=0
    except BaseException:traceback.print_exc()
    finally:meter.finish(h.U/'gpu.json');app.close(exit_code=rc)
