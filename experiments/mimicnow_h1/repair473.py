"""Project all eligible jump clips before freezing evaluation membership."""
import repair470 as solver, quality470 as qa
from source473 import *
import traceback,os
def initial(k):
    path=D/'rt'/(k+'.npz')
    v=read(path.with_suffix('.json'))
    assert digest(path)==v['ref_hash']
    with np.load(path) as z:
        return z['x'].astype(float),len(z['com']),v
def work(k):
    try:
        folder=D/'fixed'
        orig,n,v=initial(k)
        _,_,s,_=qa.geometry(orig[:n])
        z=s[...,2].min((1,2))
        i,j=read(D/'pool.json')[k]['event']
        if (z[i:j]>.01).sum()<3 or z[i:j].max()<.03 or max(z[0],z[-1])>.01:raise ValueError('missing flight or stance')
        x=orig[:n].copy()
        ref=solver.linearize(x)[2]
        for it in range(21):
            if it==10:
                os.environ.update(H1_REFINE='1',H1_TRUST='300')
            move,sl=solver.step(x,orig[:n],ref,it)
            x=solver.apply(x,move*(.85 if it<10 else .6))
            if it in [9,15,20]:
                y=qa.pack(x)
                a=qa.inspect(y,orig)
                f=folder/(k+'.npz')
                np.savez(f,x=y)
                save(f.with_suffix('.json'),dict(id=k,source=v['ref_hash'],hash=digest(f),steps=it+1,qa=a))
                if not a['issues'] or a['issues']==['collision'] and it==15:break
        return k,it+1,a['issues'] or 'PASS'
    except Exception:
        (D/'errors'/(k+'_repair.txt')).write_text(traceback.format_exc())
        return k,traceback.format_exc().splitlines()[-1]
    finally:
        for key in ('H1_REFINE','H1_TRUST'):os.environ.pop(key,None)
if __name__=='__main__':
    (D/'fixed').mkdir(exist_ok=True)
    todo=sorted(f.stem for f in (D/'rt').glob('*.json') if not (D/'fixed'/f.name).exists() and not (D/'errors'/(f.stem+'_repair.txt')).exists())
    p.batch(work,todo,6)
