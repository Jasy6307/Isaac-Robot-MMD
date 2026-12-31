"""Independent C-only training. No historical checkpoints, teachers, held data or evaluation plan."""
import argparse,os,time,traceback
from pathlib import Path
import numpy as np
import train450 as cold
import continue450 as extended
from bank44 import ROOT,HERE,digest,read,save
DEFAULT=ROOT/'U450/c_bank'

def pack(folder):
    from bank443 import training
    folder.mkdir(parents=True)
    meta={}
    clips=[]
    for k,m,x in training():
        key=('fix_' if m['group']=='retained' else 'new_')+k
        meta[key]=dict(name=m['name'],group=m['group'],native_steps=m['native_steps'],hash=m['ref_hash'])
        clips.append(x)
    assert len(meta)==327
    save(folder/'meta.json',meta)
    np.savez_compressed(folder/'references.npz',x=np.concatenate(clips),lengths=np.array(list(map(len,clips))))
    save(folder/'seal.json',{f:digest(folder/f) for f in ('meta.json','references.npz')})
    print('Packed',len(meta),sum(p.stat().st_size for p in folder.iterdir()),folder)

def load_bank(folder):
    for f,h in read(folder/'seal.json').items():
        if digest(folder/f)!=h:raise ValueError(f)
    meta=read(folder/'meta.json')
    with np.load(folder/'references.npz',allow_pickle=False) as a:
        lengths=a['lengths']
        x=a['x']
    assert len(meta)==len(lengths)==327 and len(set(d['hash'] for d in meta.values()))==327
    assert x.shape==(sum(lengths),80) and np.isfinite(x).all()
    assert all(k.startswith(('fix_','new_')) and m['group'] in ('retained','train') and m['native_steps']+61<=n for (k,m),n in zip(meta.items(),lengths))
    return meta,[cold.features(block) for block in np.split(x,lengths.cumsum()[:-1])]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=DEFAULT)
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--pack',action='store_true')
    action.add_argument('--check',action='store_true')
    action.add_argument('--train',action='store_true')
    args=p.parse_args()
    if args.pack:return pack(args.bank)
    if args.check:
        meta,data=load_bank(args.bank)
        assert all(np.isfinite(x).all() and x.shape[1]==373 for x in data)
        print('Validated',len(meta),'inputs',sum(map(len,data)),'frames')
        return
    run=ROOT/('C450_'+time.strftime('%Y%m%d_%H%M%S'))
    run.mkdir()
    cold.U=extended.U=run
    (run/'pid.txt').write_text(str(os.getpid()))
    def log(s):
        s=time.strftime('%H:%M:%S')+'  '+s
        print(s,flush=True)
        with (run/'events.txt').open('a',encoding='utf8') as f:f.write(s+'\n')
        lines=(run/'events.txt').read_text(encoding='utf8').splitlines()
        (run/'dashboard.html').write_text('<meta charset=utf-8><meta http-equiv=refresh content=10><h1>H1 · C 327</h1><pre>'+'\n'.join(lines[::-1])+'</pre>',encoding='utf8')
    cold.log=extended.log=log
    log('Dashboard '+str(run/'dashboard.html'))
    meter=cold.Meter()
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        import torch
        from src.parallel_h1 import ParallelH1
        torch.set_num_threads(2)
        env=ParallelH1(22016)
        assert env.substeps==4 and abs(env.dt*120-1)<1e-7
        meta,data=load_bank(args.bank)
        folder=run/'C';folder.mkdir()
        cold.train(env,folder,meter,None,meta,data,'C')
        summary=read(folder/'result.json')
        if summary['rounds']==144 and all(r['rate']==0 for r in summary['checks'].values()):
            torch.cuda.empty_cache()
            folder=run/'Cplus';folder.mkdir()
            extended.train(env,folder,meter,None,meta,data,'C')
        save(run/'locked.json',dict(**read(folder/'locked.json'),bank=digest(args.bank/'seal.json'),launcher=digest(Path(__file__))))
        rc=0
    except BaseException:traceback.print_exc()
    finally:meter.finish(run/'gpu.json');app.close(exit_code=rc)
if __name__=='__main__':main()
