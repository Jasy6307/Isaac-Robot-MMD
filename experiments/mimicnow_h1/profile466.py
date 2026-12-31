"""Compare same-mode warm throughput and the worst observed whole-card margin."""
from bank466 import U,digest,read,save,HERE,np
from collections import defaultdict
import json,sys

def measure(f):
    r=read(f/'result.json')
    s=read(U/'protocol.json')
    assert r['script']==s['train']==digest(HERE/'train466.py')
    assert r['parent']==s['model'] and r['bank']==digest(U/'bank.json')
    assert r['seed']==450 and r['nobs']==289 and r['size']=='C'
    n=r['envs'];m=r['rounds']
    samples=np.array(read(f/'gpu.json'))
    assert samples.shape[1]==3 and len(samples)>100
    steps=[json.loads(line) for line in (f/'steps.jsonl').read_text().splitlines()]
    coverage=np.zeros((1000,3),dtype=np.int64)
    lines=(f/'coverage.jsonl').read_text().splitlines()
    assert len(lines)==len(steps)==len(r['timings'])==m
    for j,line in enumerate(lines):
        v=json.loads(line);a=np.array(v['slots'])
        assert steps[j]['step']==v['step']==j+1 and a.shape==coverage.shape and a.min()>=0
        assert a.sum()==n*24 and steps[j]['old']==a[:327].sum()
        coverage+=a
    assert coverage.sum(1).min()==r['min_samples']>0
    times=r['timings'][2:]
    assert np.isfinite(times).all() and round(len(times)*n*24/sum(times))==r['sps']
    assert round(samples[:,1].min())<=r['min_free_mib']+1
    return dict(id=f.name,n=n,mode=r['mode'],rounds=m,initial=round(r['initial']),free=round(float(samples[:,1].min())),margin=round(float(100*samples[:,1].min()/r['total_mib']),3),
                gpu=r['gpu_pct'],sps=r['sps'],seconds=sum(r['timings']),steady=sum(times),cv=round(float(np.std(times)/np.mean(times)*100),2),
                old_fraction=r['old_fraction'],min_samples=r['min_samples'],max_kl=max(z['kl'] for z in steps))

def profile(mode):
    runs=[measure(f.parent) for f in sorted(U.glob('*/result.json'))]
    groups=defaultdict(list)
    for r in runs:
        if r['mode']==mode and r['rounds']==9:groups[r['n']].append(r)
    ranked={}
    for n,rows in groups.items():
        eligible=[r for r in runs if r['n']==n and r['mode']==mode]
        free=min(r['margin'] for r in eligible)
        speed=round(n*24*7*len(rows)/sum(r['steady'] for r in rows))
        ranked[n]=dict(runs=len(rows),min_margin=free,sps=speed,eligible=10<=free<=14)
        print(n,ranked[n])
    valid=[n for n,m in ranked.items() if m['eligible']]
    winner=max(valid,key=lambda n:(ranked[n]['sps'],ranked[n]['min_margin'])) if valid else None
    save(U/('profile_'+mode+'.json'),dict(runs=runs,pooled=ranked,winner=winner))
    return winner
if __name__=='__main__':print('selected',profile(sys.argv[1] if len(sys.argv)>1 else 'teacher'))
