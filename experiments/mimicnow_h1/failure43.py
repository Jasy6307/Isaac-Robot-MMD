"""Inspect per-step deviations of the first copy at each training checkpoint."""
import numpy as np,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def inspect(folder,step,k):
    keys=read(folder/'training.json')['keys']
    i=keys.index(k)
    t=np.load(folder/f'state{step:04}.npy',mmap_mode='r')[:,i]
    with np.load(root/('U43dev' if i<54 else 'U43extra')/(k+'.npz')) as m:
        x=m['x']
        n=len(x)-1
        z=m['sole'][1:,...,2].min(2)
    s=t[:n]
    r=x[1:]
    q=s[:,3:7]
    a,b,c,d=q.T
    R=r[:,3:12].reshape(-1,3,3)
    loc=lambda v:np.einsum('nij,ni->nj',R,v)
    err=loc(s[:,:3]-r[:,:3])
    ev=loc(s[:,7:10]-r[:,12:15])
    baseV=loc(r[:,12:15])
    up=loc(np.stack((2*(b*d+a*c),2*(c*d-a*b),1.-2*(b*b+c*c)),axis=1))
    tilt=np.rad2deg(np.arccos(up[:,2].clip(-1.,1.)))
    heading=np.rad2deg(np.angle(np.exp(1j*(np.arctan2(2*(a*d+b*c),1.-2*(c*c+d*d))-np.arctan2(r[:,6],r[:,3])))))
    term=s[:,2]<np.minimum(r[:,2]-.20,.70)
    finish=np.argmax(term)+1 if term.any() else n
    idx=np.r_[0:finish:5]
    idx=idx[max(0,len(idx)-11):]
    print(k,'finish',finish,'t v_ref   err/cm   dV/cm_s   tiltX Y yaw    h_ref  h_obs  force/10')
    for j in idx:
        z0=z[min(j,len(z)-1)]
        a=np.r_[100*baseV[j,:2],100*err[j],100*ev[j],57*up[j,:2],heading[j],100*z0,100*s[j,75:77],s[j,77:79]/10]
        print(j+1,' '.join(str(int(np.rint(v))) for v in a))
if __name__=='__main__':
    for key in sys.argv[3:]:inspect(root/sys.argv[1],int(sys.argv[2]),key)
