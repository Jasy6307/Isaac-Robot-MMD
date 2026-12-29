"""Run further projections on flagged sources only. All attempts are retained."""
from prep443 import U,read,sys,batch
def retry(job):
    from retarget443 import run
    k,d,mode,end=job
    for level in range(mode,end+1):
        name=f'r{level}'
        record=U/name/(k+'.json')
        if not record.exists():
            log=run((k,d,level,name))
            print('attempt',level,*log,flush=True)
        if not read(record)['qa']['warnings']:return k,name
    return k,'unresolved'
if __name__=='__main__':
    workers,mode,end,*keys=sys.argv[1:]
    for m in range(int(mode),int(end)+1):(U/f'r{m}').mkdir(exist_ok=True)
    data=read(U/'sources.json')
    tasks=[]
    for k,d in data.items():
        if keys and k not in keys:continue
        a=U/'r0'/(k+'.json')
        if not a.is_file() or not read(a)['qa']['warnings']:continue
        if any(f.is_file() and not read(f)['qa']['warnings'] for f in (U/f'r{m}'/(k+'.json') for m in range(3,int(end)+1))):continue
        tasks.append((k,d,int(mode),int(end)))
    if tasks:batch(retry,tasks,int(workers))
