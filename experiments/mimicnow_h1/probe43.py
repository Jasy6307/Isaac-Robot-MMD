"""Read-only source inspection and previous solver baseline on former blind trials."""
from repair41 import *
from repair42 import bow
from pathlib import Path

def original(key):
    m=read(root/'U42blind'/(key+'.json'))
    t=m['start']
    n=m['steps']+1
    src=root/'U42source'/('CMU' if key[0]=='E' else 'STYLE')/(key+'.npz')
    assert digest(src)==m['input_hash']
    with np.load(src) as f:
        p=smooth(f['p'][t:t+n],1.2)
        orig=f['heights'][t:t+n]*m['qa']['scale']
    v=p[:,3]-p[:,10]
    yaw=smooth(np.unwrap(np.arctan2(-v[:,0],v[:,1])),1)
    p=(p-p[0,0]*[1,1,0])@zrot(yaw[0])*m['qa']['scale']
    p0=p[:,0].copy()
    p0[:,2]+=.0494+.08705-(p[:,[5,12],2]-smooth(np.maximum(orig-.008,0),.65)).min(1)
    p0[:,2]=smooth(p0[:,2],1.3)
    arm=unit(p[:,[8,15]]-p[:,[7,14]])*.215+unit(p[:,[9,16]]-p[:,[8,15]])*.205
    return m,p,(p0,arm,orig)
def baseline(k):
    m,p,src=original(k)
    arr=dict(np.load(root/'U42blind'/(k+'.npz')))
    lines=[]
    for f in [solve,bow]:
        qa=m['qa'].copy()
        z=arr.copy()
        try:
            x=f(z['x'][:-60].astype(float),z['adjusted_heights'],z['heights'],src)
            update(z,qa,src,x)
            lines.append((k,f.__name__,qa['warnings'],[round(qa[i],4) for i in ['id_feasible','slip_mps','sole_rms_cm','root_shift_cm','max_depth_mm','max_stance_mps']],np.round(norm(x[[0,-2],12:14]),2)))
        except Exception as e:lines.append((k,f.__name__,str(e)))
    for line in lines:print(*line,flush=True)
def inspect(k):
    m,p,src=original(k)
    p0,arm,h=src
    anv=norm(np.gradient(p[:,[5,12],:2],axis=0))*30
    toe=norm(np.gradient(p[:,[6,13],:2],axis=0))*30
    v=norm(np.gradient(p0[:,:2],axis=0))*30
    print(k,'xyL/R rel to root m,foot speed, toe speed, heights cm,raw z: ankle+toe (cm),root z(cm),speed')
    for i in range(0,len(p),4):
        print('%3d'%i,' '.join('%4.2f'%a for a in np.r_[(p[i,[5,12],:2]-p[i,0,:2]).ravel(),anv[i],toe[i],h[i]*100,p[i,[5,6,12,13],2]*100,p0[i,2]*100,v[i]]))
if __name__=='__main__':
    if 'baseline' in sys.argv:
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(baseline,[k for k,v in read(root/'U42blind/manifest.json').items() if v['qa']['warnings']]))
    else:
        for k in sys.argv[1:]:inspect(k)
