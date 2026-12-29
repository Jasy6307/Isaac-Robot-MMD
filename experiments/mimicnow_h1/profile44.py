"""Choose and validate a U4.4 capacity profile on a live PhysX + PPO workload."""
import statistics
from bank44 import *

def select():
    choice=read(RUN/'size_choice.json')
    arm=choice['best']['arm']
    rows=[]
    for path in sorted(RUN.glob('perf*/'+arm+'/result.json')):
        r=read(path)
        cfg=read(path.parent/'config.json')
        controls=cfg['recipe']['config']
        assert controls['perf'] and controls['bank_slots']==5000 and controls['seed']==4401
        assert controls['pilot']=='U44pilot' and controls['arms']==[arm]
        assert cfg['recipe']==read(path.parent.parent/'protocol.json')
        assert cfg['recipe']['seal']==digest(ROOT/'U44pilot/seal.json')
        assert controls['lr']==.000075 and controls['distill']==.22
        assert cfg['n']==r['n']==controls['n'] and controls['rounds']==9
        assert cfg['parent']==HASH and cfg['size']==arm[1] and cfg['method']==arm[0]
        assert all(digest(HERE/f)==h for f,h in cfg['recipe']['files'].items())
        t=r['timings']
        assert len(t)>=8 and len(t)==r['step']==controls['rounds']
        assert sum(r['samples'].values())==r['step']*r['n']*24
        assert r['sps']==round((len(t)-2)*r['n']*24/sum(t[2:]))
        row={k:r[k] for k in ('n','sps','free_pct','seconds','step','min_free_mib','total_mib','gpu_pct','params')}
        gpu=path.parent.parent/'gpu0.json'
        samples=read(gpu)
        assert round(min(s[1] for s in samples))==r['min_free_mib']
        row.update(initial_free_mib=round(samples[0][1]),gpu_sha256=digest(gpu),recipe_sha256=digest(path.parent/'config.json'))
        row.update(median_sps=round(r['n']*24/statistics.median(t[2:])),all_sps=round(r['n']*24*len(t)/sum(t)),
                   step_cv=statistics.pstdev(t[2:])/statistics.mean(t[2:]),file=str(path),sha256=digest(path))
        rows.append(row)
        print(path.parent.parent.name,r['n'],r['sps'],row['median_sps'],row['free_pct'])
    if len(rows)<3:raise RuntimeError('Need at least three measurements')
    eligible=[r for r in rows if 10.<=r['free_pct']<=14.]
    if not eligible:raise RuntimeError('No configuration in the reserve band. Test a nearby parallel count.')
    best=max(eligible,key=lambda r:r['sps'])
    profile=dict(arm=arm,n=best['n'],pilot='U44pilot',physics_hz=120,control_hz=30,horizon=24,minibatches=6,
        epochs=4,distill=.22,lr=.000075,seed=4401,base=HASH,slots_measured=5000,
        selection=digest(RUN/'size_choice.json'),best=best,rows=rows,program=digest(Path(__file__)))
    save(RUN/'profile.json',profile)
    event('select',arm,f"吞吐与余量实测 · {arm}　{best['n']:,} 并行　{best['sps']:,} 步/秒　最低余量 {best['free_pct']:.2f}%")
if __name__=='__main__':select()
