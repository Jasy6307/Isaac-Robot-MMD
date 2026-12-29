"""Read stored parallel diagnostics. Never opens the new test batch."""
import numpy as np,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
p=root/sys.argv[1]
step=int(sys.argv[2])
keys=json.loads((p/'training.json').read_text())['keys']
s=np.load(p/f'state{step:04}.npy')
for k in sys.argv[3:]:
    i=keys.index(k)
    with np.load(root/('U43dev' if i<54 else 'U43extra')/(k+'.npz')) as d:
        r=d['x']
        sole=np.concatenate([d['sole'],d['sole'][-1:].repeat(60,0)])
    y=s[:len(r)-1,i]
    print(k,'sec  Ref_XYZ   Err_XYZ  Vref  V_err  Ref/obsZ(LR) Force(LR)  dQ')
    v=r[1:,12:15]
    err=y[:,:3]-r[1:,:3]
    speed_error=y[:,7:10]-v
    q=np.rad2deg(abs(y[:,13:44]-r[1:,18:49])).mean(1)
    for j in range(len(y)):
        if j%5==0 or j+1 in (len(r)-61,len(r)-60,len(y)):
            def vec(a):return ' '.join('%4d'%round(t) for t in a)
            print('%3d'%(j+1), vec(r[j+1,:3]*100),vec(err[j]*100),vec(v[j]*100),vec(speed_error[j]*100),
                  vec(sole[j+1,...,2].min(1)*100),vec(y[j,75:77]*100),vec(y[j,77:79]),round(float(q[j]),1))
        if err[j,2]<-.22:break
