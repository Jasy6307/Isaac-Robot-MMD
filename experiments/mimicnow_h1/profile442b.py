"""Select the fastest measured large-policy PPO profile at the requested whole-GPU reserve."""
from pathlib import Path
import statistics
from bank44 import ROOT,HASH,HERE,digest,read,event
from learn442b import RUN,validate,no_replace
from train442b import workspace

BAND=(10.,14.)
def choose(rows):
    # Each timing is total transitions / total time, after 2 warmup rounds.
    # Repetitions, if any, must all be safe. Pool timed rounds by environment count.
    totals=[]
    for n in sorted(set(r['n'] for r in rows)):
        group=[r for r in rows if r['n']==n]
        floor=min(r['free_pct'] for r in group)
        if not BAND[0]<=floor<=BAND[1]:continue
        t=sum(r['timed_s'] for r in group)
        totals.append(dict(n=n,sps=round(sum(r['timed_steps'] for r in group)/t),free_pct=floor,
                           measured=[r['job'] for r in group]))
    if not totals:raise ValueError('No completed measurement in the target range')
    return max(totals,key=lambda r:(r['sps'],r['free_pct']))

def measure(job,lr):
    folder=RUN/job
    controls=read(folder/'protocol.json')['config']
    n=controls['n']
    d=validate(job,n,lr,True)
    times=d['timings']
    assert len(times)==9
    gpu=folder/'gpu0.json'
    samples=read(gpu)
    assert len(samples)>50
    # Meter starts before Kit initialization. Report both overall and training minima.
    floor=round(min(s[1] for s in samples))
    assert floor<=d['min_free_mib'] and abs(100*d['min_free_mib']/d['total_mib']-d['free_pct'])<.02
    lengths=read(folder/'cache/meta.json')['lengths']
    frames=sum(lengths[i%len(lengths)] for i in range(controls['bank_slots']))
    assert len(lengths)==87 and frames==892171
    return dict(job=job,n=n,sps=d['sps'],all_sps=round(9*n*24/sum(times)),
                median_sps=round(n*24/statistics.median(times[2:])),step_cv=statistics.pstdev(times[2:])/statistics.mean(times[2:]),
                timed_s=sum(times[2:]),timed_steps=7*n*24,initial_mib=round(samples[0][1]),
                whole_min_mib=floor,min_free_mib=d['min_free_mib'],total_mib=d['total_mib'],
                free_pct=round(100*floor/d['total_mib'],2),gpu_pct=d['gpu_pct'],frames=frames,
                result=digest(folder/'CL/result.json'),protocol=digest(folder/'protocol.json'),gpu=digest(gpu))

def build(jobs):
    choice=read(RUN/'lr_choice.json')
    assert choice['script']==digest(HERE/'learn442b.py')
    assert choice['proof']==digest(RUN/'lr_audit.json')
    winner=choice['best']
    assert digest(Path(winner['file']))==winner['sha256']
    lr=winner['lr']
    rows=[measure(job,lr) for job in sorted(jobs)]
    for r in rows:print(r['job'],r['sps'],r['free_pct'],'%')
    if len({r['n'] for r in rows})<3:raise ValueError('Need at least three distinct parallel counts')
    best=choose(rows)
    return dict(schema='h1-u442b.1',arm='CL',size='L',method='C',widths=[1024,768,512],base=HASH,
                lr=lr,value_lr=.00045,n=best['n'],pilot='U44pilot',seed=4401,distill=.22,rounds=36,check=12,
                physics_hz=120,control_hz=30,horizon=24,minibatches=6,epochs=4,slots_measured=5000,
                band_pct=list(BAND),selection=digest(RUN/'lr_choice.json'),best=best,rows=rows,
                program=digest(Path(__file__)),launcher=digest(HERE/'train442b.py'))

def main():
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    workspace()
    jobs=[f.parent.parent.name for f in RUN.glob('perf*/CL/result.json')]
    p=build(jobs)
    b=p['best']
    print('SELECT',b)
    if args.preview:return
    if (RUN/'profile.json').exists():raise FileExistsError('Profile already sealed')
    no_replace(RUN/'profile.json',p)
    event('select','CL',f"大型 L · 初始学习率 {p['lr']:.6f} · {p['n']:,} 并行 · {b['sps']:,} 步/秒 · 最低余量 {b['free_pct']:.2f}%")

if __name__=='__main__':main()
