"""Immutable C1 zero-shot run on 873 references. Keep C1 regression files untouched."""
from pool46 import W,read,save,digest,np,Path,sys
from unittest.mock import patch
import c1
L=W/'library'
OUT=W/'zero'
original=c1.protocol
def protocol():
    seal=read(L/'seal.json')
    assert seal['model']==original()['model']
    for f,h in seal['files'].items():assert digest(L/f)==h
    return dict(**original(),dataset=digest(L/'seal.json'))
def plan(split):
    data=read(L/'eval.json')
    assert len(data)==873
    return {k:dict(d,path=str(L/d['path'])) for k,d in data.items()}
def audit():
    import torch,eval443
    from src.u444 import obs
    from src.kinematics import Kinematics
    from src.robot import load
    from audit444 import inspect_clip,replay
    torch.set_num_threads(2)
    s=read(OUT/'summary.json')
    p=plan(None)
    assert all(s[k]==v for k,v in protocol().items())
    assert p==read(OUT/'plan.json') and digest(OUT/'plan.json')==s['plan']
    assert list(p)==list(s['items']) and s['groups']==eval443.groups(s['items'])
    actor=c1.actor();fk=Kinematics(load());refs,origins=c1.grid()
    result={}
    with torch.inference_mode():
        for i,page in enumerate(eval443.pages(p,refs)):
            records={}
            for j,k in page.items():
                v=s['items'][k]
                assert v['group']==p[k]['group'] and len(v['outcomes'])==16 and sum(v['outcomes'])==16*v['pass_rate']
                result[k],records[k]=inspect_clip(OUT,k,p[k],v,i,j,origins,fk)
            for k,e in replay(actor,records,obs).items():
                assert e<1.e-5
                result[k]['cmd_error']=e
    assert result.keys()==p.keys()
    save(OUT/'audit.json',dict(verified=True,items=result,model=s['model'],summary=digest(OUT/'summary.json'),plan=s['plan'],repetitions=16))
    print({k:v['majority'] for k,v in s['groups'].items()},max(a['cmd_error'] for a in result.values()))
if __name__=='__main__':
    with patch.object(c1,'protocol',protocol),patch.object(c1,'selection',plan):
        if '--check' in sys.argv:
            import torch
            torch.set_num_threads(2)
            c1.execute(None,plan(None))
        elif '--audit' in sys.argv:audit()
        elif '--run' in sys.argv:c1.evaluate(W,'zero')
        else:raise ValueError('explicit action required')
