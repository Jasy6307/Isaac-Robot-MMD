"""Training-only diagnostic: same 24 inputs and projection settings without either new orientation channel."""
from prep443 import U,read,digest,save,batch,np
from unittest.mock import patch
def task(pair):
    k,d,run=pair
    import retarget443 as rt
    assert d['group']=='train' and d['pilot'] and run in ('r0','r3')
    mode=int(run[1:])
    def skip(x,d,mode):
        return {},{}
    with patch.object(rt,'orientation',skip):
        arr,meta=rt.build(k,d,mode)
    path=U/'control'/(k+'.npz')
    with path.open('xb')as f:np.savez(f,**arr)
    save(path.with_suffix('.json'),dict(ref_hash=digest(path),**meta))
    return k,meta['qa']['warnings'] or 'ok'
if __name__=='__main__':
    lib=read(U/'library/manifest.json')
    entries=[(k,d,lib[k]['method']) for k,d in read(U/'sources.json').items() if d['pilot']]
    assert len(entries)==24
    (U/'control').mkdir(exist_ok=False)
    batch(task,entries,6)
