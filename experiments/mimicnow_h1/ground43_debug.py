"""Compact engineering view of support / slip / reach on a candidate; read-only."""
from ground43 import *
def groups(a):
    return ' '.join(str(r[0])+(('-'+str(r[-1])) if len(r)>1 else '') for r in runs(a))
def show(folder,k):
    m,p,(p0,arm,h),seed=source(k)
    a=np.load(root/folder/(k+'.npz'))
    x=a['x'][:-60]
    q=x[:,18:49]
    heel=a['sole'][:,:,:2,2].mean(2)
    toe=a['sole'][:,:,2:,2].mean(2)
    z=a['sole'][...,2].min(2)
    s=a['sole']
    v=norm(np.diff(s[...,:2],axis=0))*30
    sp=np.where((s[1:,...,2]<.01)&(s[:-1,...,2]<.01),v,0).max((1,2))
    p2=x[:,:3]-p0
    idx=np.where(norm(p2)>.097)[0]
    y=a['planned_stance']
    print(k,'stance',groups(y[:,0]),'|',groups(y[:,1]),'fail',groups(np.r_[False,~a['id_ok'],False]),'fast',groups(sp>.2))
    print('root delta cm',np.round(np.max(abs(p2),axis=0)*100,2),'max',norm(p2).argmax(),idx,'z range',np.round([x[:,2].min(),x[:,2].max()],3),'peak clearance',np.round(z.max(0),3))
    for d in J:
        f=(q[:,d]<=limits[d,0]+.0002)|(q[:,d]>=limits[d,1]-.0002)
        vel=abs(np.diff(q[:,d]))*30
        if f.any() or vel.max()>10:print(d,'lim',groups(f),'vel',groups(vel>10))
    if '--steps' in sys.argv:
        for i in range(0,len(x),2):
            print('%3d'%i, *['*' if y[i,j] else '-' for j in range(2)], 'ok' if i==0 or i==len(x)-1 or a['id_ok'][i-1] else 'XX', ' '.join('%4.1f'%val for val in np.r_[x[i,2]*100, p2[i]*100, z[i]*100, np.maximum(heel[i]-toe[i],0)*100, x[i,[26,39]], x[i,[27,40]],np.r_[0,sp][i]*100]))
if __name__=='__main__':
    for k in sys.argv[2:]:
        if not k.startswith('-'):show(sys.argv[1],k)
