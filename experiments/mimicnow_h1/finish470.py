"""Second projection around the collision-free M0655 solution to remove dynamics drift."""
from quality470 import *
if __name__=='__main__':
    os.environ['H1_REFINE']='1'
    k='M0655'
    orig,n,_=original(k)
    ref=linearize(orig[:n])[2]
    x=np.load(U/'run2/M0655_35.npy')
    os.environ['H1_TRUST']='300'
    out=U/'finalfit';out.mkdir()
    for t in range(40):
        d,sl=step(x,orig[:n],ref,t)
        x=apply(x,d*.75)
        if t%3==2:
            np.save(out/f'{k}_{t}.npy',x)
            m=inspect(pack(x),orig)
            print(t,round(abs(d).max(),5),m['issues'],m['failed'],round(m['force'],3),round(m['torque'],3),m['collision'],flush=True)
            if not m['issues'] and m['force']<2 and m['torque']<1:break
