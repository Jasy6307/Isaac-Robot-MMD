"""Offline development tuning. Never accepts held-out recordings."""
from ground43 import *
def execute(t):
    k,mode,path=t
    dest=path/str(mode)
    dest.mkdir(exist_ok=True)
    try:
        m=job((k,dest,mode))
        return m
    except Exception:
        import traceback
        traceback.print_exc()
        return None
if __name__=='__main__':
    assert sys.argv[1].isidentifier()
    dest=root/sys.argv[1]
    dest.mkdir(exist_ok=False)
    seq=sys.argv[3:]
    assert all(k[0] in 'EPAB' for k in seq)
    jobs=[(k,int(i),dest) for k in seq for i in sys.argv[2].split(',')]
    with ProcessPoolExecutor(max_workers=min(6,len(jobs))) as pool:
        result=list(pool.map(execute,jobs))
    write(dest/'sweep.json',{str(i)+'/'+k:r for (k,i,_),r in zip(jobs,result)})
    assert all(r for r in result)
