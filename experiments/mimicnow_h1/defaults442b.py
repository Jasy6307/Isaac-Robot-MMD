"""Production H1 training defaults. Deployed inference remains on its frozen weights."""
from bank44 import ROOT,HERE,digest,read,source
from learn442b import RUN
from profile442b import build
from train442b import run
from launch44 import verify_splits

def verified_profile():
    if not __debug__:raise RuntimeError("Use normal Python, with input checks enabled")
    profile=read(RUN/'profile.json')
    assert profile['schema']=='h1-u442b.1' and profile['arm']=='CL'
    jobs=[r['job'] for r in profile['rows']]
    assert len(set(jobs))==len(jobs) and all(j.isidentifier() and j.startswith('perf') for j in jobs)
    assert profile==build(jobs)
    return profile

def resolve_large(args):
    p=verified_profile()
    refs,meta=source(args.pilot,False)
    verify_splits(args.pilot,meta)
    n=p['n'] if args.n is None else args.n
    assert 75<len(refs)<=n and 256<=n<=32768 and n%256==0
    frames=sum(map(len,refs))
    if frames>p['rows'][0]['frames']:
        print('Feature storage exceeds measured frames; retest the reserve for this library.')
    job=RUN/args.job
    if args.resume:
        if not (job/'protocol.json').exists():raise ValueError('Missing matching job to resume')
    elif job.exists() or (RUN/(args.job+'_launch.json')).exists():
        raise FileExistsError(job)
    params=[args.job,'--n',str(n),'--arms',p['arm'],'--pilot',args.pilot,'--rounds',str(args.rounds),
            '--check',str(args.check),'--seed',str(args.seed),'--lr',str(p['lr']),'--distill',str(p['distill'])]
    if args.resume:params.append('--resume')
    print('U4.4.2b',p['arm'],p['widths'],'actor lr',p['lr'],'environments',n,'clips',len(refs),'frames',frames,
          'samples per round',n*p['horizon'],'per minibatch',n*p['horizon']//p['minibatches'])
    print('Dashboard:',RUN/'dashboard.html')
    return params

def main(args):
    params=resolve_large(args)
    if not args.check_only:run(params)
