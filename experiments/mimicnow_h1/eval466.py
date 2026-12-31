"""Matched C1 origins on training motions only, with independent CPU command replay."""
from bank466 import U,L,HERE,SEAL,verify,read,save,digest,np,c1
from unittest.mock import patch
from pathlib import Path
import sys,eval443
base=c1.protocol

def plan(split):
    ids=read(L/'split.json')
    db=read(L/'manifest.json')
    prior=read(U/'history.json')
    result={}
    for k,d in prior.items():
        token=k.split('_',1)[1]
        v=db[token]
        group='old' if v['split']=='C1' else 'added'
        assert token in ids['C1' if group=='old' else 'train']
        assert d['ref_hash']==v['ref_hash']
        result[k]=dict(path=str(L/v['path']),ref_hash=v['ref_hash'],group=group,name=v['name'])
    assert len(result)==1000
    return result

def protocol(folder):
    s=base()
    assert digest(L/'seal.json')==SEAL
    if folder!=U/'baseline':
        ck=folder/'policy0036.pt'
        r=read(folder/'result.json')
        assert r['rounds']==36 and r['parent']==s['model']
        assert r['checks']['36']['sha256']==digest(ck)
        s.update(tag=folder.name,model=digest(ck),checkpoint=str(ck))
    return dict(**s,library=SEAL)

def candidate(folder,device='cpu'):
    import torch
    from src.u444 import Policy
    s=protocol(folder)
    v=torch.load(s['checkpoint'],map_location='cpu',weights_only=True)
    net=Policy()
    net.load_state_dict(v['model'])
    return net.to(device).eval()

def audit(folder):
    import torch
    from src.u444 import obs
    from src.kinematics import Kinematics
    from src.robot import load
    from audit444 import inspect_clip,replay
    torch.set_num_threads(2)
    out=folder/'eval'
    spec=protocol(folder)
    s=read(out/'summary.json')
    p=plan(None)
    assert all(s[k]==v for k,v in spec.items())
    assert read(out/'plan.json')==p and digest(out/'plan.json')==s['plan']
    assert list(p)==list(s['items']) and eval443.groups(s['items'])==s['groups']
    actor=candidate(folder)
    refs,origins=c1.grid()
    fk=Kinematics(load())
    result={}
    history=read(U/'history.json')
    with torch.inference_mode():
        for i,page in enumerate(eval443.pages(p,refs)):
            records={}
            for slot,k in page.items():
                v=s['items'][k]
                assert v['planned']==history[k]['planned'] and v['group']==p[k]['group']
                assert len(v['outcomes'])==16 and sum(v['outcomes'])==16*v['pass_rate']
                result[k],records[k]=inspect_clip(out,k,p[k],v,i,slot,origins,fk)
            for k,e in replay(actor,records,obs).items():
                assert e<1e-5
                result[k]['cmd_error']=e
    assert result.keys()==p.keys()
    save(out/'audit.json',dict(verified=True,items=result,model=s['model'],summary=digest(out/'summary.json'),plan=s['plan'],repetitions=16))
    print(folder.name,{g:v['majority'] for g,v in s['groups'].items()},max(v['cmd_error'] for v in result.values()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1].isidentifier()
    folder=U/sys.argv[1]
    if '--audit' in sys.argv:audit(folder)
    else:
        with patch.object(c1,'protocol',lambda:protocol(folder)),patch.object(c1,'actor',lambda d:candidate(folder,d)),patch.object(c1,'selection',plan):
            if '--check' in sys.argv:
                import torch
                torch.set_num_threads(2)
                c1.execute(None,plan(None))
            else:c1.evaluate(folder,'eval')
