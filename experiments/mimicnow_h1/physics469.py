"""Split supported inverse dynamics from unsupported COM dynamics."""
from diagnose469 import U,BASE,read,save,np,mass,com,fk,torch,Path,digest
from src import u4_check
from unittest.mock import patch
from copy import deepcopy
from scipy.optimize import linprog,OptimizeWarning
import warnings
def solve(*args,**kwargs):
    kwargs['options']=dict(kwargs.get('options',{}),threads=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        return linprog(*args,**kwargs)
def main():
    p=read(BASE/'selected/eval/plan.json')
    rows=read(U/'diagnosis.json')['rows']
    report={}
    doubled=deepcopy(u4_check.rig)
    for i in list(range(5,11))+list(range(18,24)):doubled['joints'][i]['effort']*=2
    for v in rows:
        if v['category']!='跳跃与落地':continue
        k=v['id'];path=Path(p[k]['path'])
        assert digest(path)==p[k]['ref_hash']
        with np.load(path) as data:
            x=data['x'][:len(data['com'])]
            c=com(x)
            np.testing.assert_allclose(c,data['com'],atol=2e-6)
            sole=data['sole']
            q=torch.as_tensor(x,dtype=torch.float64)
            pos,rot,*_=fk(q[:,:3],q[:,3:12].reshape(-1,3,3),q[:,12:15],q[:,15:18],q[:,18:49],q[:,49:])
            with patch.object(u4_check,'linprog',solve):
                ok=u4_check.dynamics(pos.numpy(),rot.numpy(),sole)
                with patch.object(u4_check,'rig',doubled):
                    extra=u4_check.dynamics(pos.numpy(),rot.numpy(),sole)
            stored=data['id_ok']
        air=sole[...,2].min((1,2))>.01
        core=air[1:-1]&air[:-2]&air[2:]
        grounded=~air[1:-1]
        F=mass.sum()*(np.diff(c,n=2,axis=0)*900+[0,0,9.81])
        fail=np.flatnonzero(grounded&~ok)+1
        t=v.get('takeoff',-99);land=v.get('landing',-99)
        report[k]=dict(high=v['peak_cm']>10,disagree=int((ok!=stored).sum()),ground=int(grounded.sum()),
           failed=fail.tolist(),push_fail=int(((fail>=t-9)&(fail<t)).sum()),land_fail=int(((fail>=land)&(fail<land+12)).sum()),
           rescue=int((~ok&extra&grounded).sum()),core=int(core.sum()),free_ok=int(((abs(F[core])<=8).all(1)).sum()),
           force=np.linalg.norm(F[core],axis=1).tolist())
    save(U/'physics.json',report)
    for high in (True,False):
        d=[v for v in report.values() if v['high']==high]
        print(high,{k:sum(v[k] for v in d) for k in ('disagree','ground','push_fail','land_fail','rescue','core','free_ok')},
              'fail',sum(len(v['failed']) for v in d),'median N',np.median([f for v in d for f in v['force']]))
if __name__=='__main__':main()
