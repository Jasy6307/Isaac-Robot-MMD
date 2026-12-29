"""H1 training: new jobs use U4.4.2b L; --legacy-s reproduces the U4.4 S profile.
Run with --check-only to inspect the resolved settings before allocating any GPU memory.
"""
import argparse,sys
from bank44 import *

def verify_splits(pilot,meta):
    # Keep V01–V06 held out even when a later pilot adds its own test partition.
    held=ROOT/'U43blind/manifest.json'
    assert digest(held)==read(CP.parent/'freeze.json')['blind_sha256']
    blocked={v['original']['sha256'] for v in read(held).values()}
    assert len(blocked)==16
    assert digest(ROOT/'U44pilot/seal.json')==read(RUN/'forget2/protocol.json')['seal']
    for name in dict.fromkeys(['U44pilot',pilot]):
        path=ROOT/name
        seal=read(path/'seal.json')
        for f in ('split.json','manifest.json','plan.json'):
            assert digest(path/f)==seal[f]
        manifest=read(path/'manifest.json')
        test=read(path/'split.json')['test']
        reserved={manifest[k]['original']['sha256'] for k in test}
        assert len(reserved)==len(test)
        blocked.update(reserved)
    if blocked.intersection(v['source'] for v in meta.values()):
        raise ValueError('A reserved test recording was found in the training library')

def resolve(args):
    if not __debug__:raise RuntimeError("Do not disable the data integrity checks with -O")
    profile=read(RUN/'profile.json')
    assert profile['base']==HASH and digest(CP)==HASH and profile['selection']==digest(RUN/'size_choice.json')
    assert digest(HERE/'profile44.py')==profile['program']
    row=profile['best']
    path=Path(row['file'])
    assert digest(path)==row['sha256'] and digest(path.parent/'config.json')==row['recipe_sha256']
    assert digest(path.parent.parent/'gpu0.json')==row['gpu_sha256']
    measured=read(path)
    assert all(row[k]==measured[k] for k in ('n','free_pct','sps','min_free_mib','step'))
    assert row==max((r for r in profile['rows'] if 10<=r['free_pct']<=14),key=lambda r:r['sps'])
    recipe=read(path.parent/'config.json')['recipe']
    assert all(digest(HERE/f)==h for f,h in recipe['files'].items())
    assert profile['n']==row['n'] and [profile['arm']]==recipe['config']['arms']
    assert all(profile[k]==recipe['config'][k] for k in ('lr','distill','seed','n','pilot'))
    assert profile['arm']==read(RUN/'size_choice.json')['best']['arm']
    refs,meta=source(args.pilot,False)
    verify_splits(args.pilot,meta)
    frames=sum(map(len,refs))
    mib=frames*373*4/2**20
    n=args.n or profile['n']
    assert len(refs)<=n and len(refs)>75 and n%256==0 and n<=32768
    if frames>900000:
        print('Feature bank exceeds the profiled frame count; recheck memory with a representative performance run.')
    params=[args.job,'--n',str(n),'--pilot',args.pilot,'--arms',profile['arm'],'--rounds',str(args.rounds),
            '--check',str(args.check),'--lr',str(profile['lr']),'--distill',str(profile['distill']),'--seed',str(args.seed)]
    if args.resume:params+=['--resume']
    print('Resolved U4.4',profile['arm'],n,'environments,',len(refs),'training clips,',frames,'frames,',round(mib,2),'MiB')
    print('Dashboard:',RUN/'dashboard.html')
    return params

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',help='New run directory name within U44')
    p.add_argument('--pilot',default='U44pilot')
    p.add_argument('--rounds',type=int,default=36)
    p.add_argument('--check',type=int,default=12)
    p.add_argument('--seed',type=int,default=4401)
    p.add_argument('--n',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--legacy-s',action='store_true',help='Use the previous U4.4 S configuration explicitly')
    args=p.parse_args()
    assert args.pilot.isidentifier() and args.job.isidentifier() and args.rounds>0 and args.check>0
    old_job=(RUN/args.job/'protocol.json').is_file()
    large_job=(ROOT/'U442b'/args.job/'protocol.json').is_file()
    if not args.legacy_s and not (args.resume and old_job and not large_job):
        from defaults442b import main as launch_large
        launch_large(args)
        raise SystemExit
    cmd=resolve(args)
    if not args.check_only:
        sys.argv=['train44.py',*cmd]
        from train44 import main
        main()
