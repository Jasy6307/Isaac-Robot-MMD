"""Reapply the H1 retargeter with airborne evidence independent of horizontal speed."""
from source473 import *
from unittest.mock import patch
def worker(arg):
    k,d=arg
    import retarget443 as rt,ground43 as g
    from src.u4_ik import runs
    p.U=rt.U=D
    x,h=p.sample(d)
    def contacts(points,height,may_run):
        stance,clean,drift,_,spd=g.contacts(points,height,False)
        # Vertical jumps and stationary hops must not be classified as stance.
        z=gaussian_filter1d(points[:,0,2],1.)
        acc=np.gradient(np.gradient(z))*900
        air=np.zeros(len(points),bool)
        for seg in runs(clean.min(1)>.019):
            if len(seg)<2 or seg[0]<2 or seg[-1]>len(points)-3:continue
            if np.mean(acc[seg])<-1.1 and clean[seg].min(1).max()>.029:
                air[seg]=True
        i,j=d['event']
        if not air[i:j].any():raise ValueError('source event missing')
        stance[air]=False
        return stance,clean,drift,air,spd
    try:
        p.seed(arg)
        with patch.object(rt,'contacts',contacts):
            rt.run((k,d,6,'rt'))
        v=read(D/'rt'/(k+'.json'))['qa']
        return k,v['planned_flight'],round(v['native_rms_cm'],2),round(v['max_depth_mm'],2),round(v['slip_mps'],3),v['warnings']
    except Exception:
        import traceback
        (D/'errors'/(k+'.txt')).write_text(traceback.format_exc())
        return k,'error',traceback.format_exc().splitlines()[-1]
if __name__=='__main__':
    for name in ('seed','rt','errors'):(D/name).mkdir(exist_ok=True)
    a=read(D/'pool.json')
    todo=[(k,d) for k,d in a.items() if d['explicit'] and not (D/'rt'/(k+'.json')).exists()]
    todo.sort(key=lambda pair:(int(pair[0][1:])%4,int(pair[0][1:])))
    p.batch(worker,todo,6)
