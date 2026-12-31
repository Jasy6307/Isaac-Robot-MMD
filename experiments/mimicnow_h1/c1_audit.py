"""Replay recorded commands on CPU and check the sealed per-origin C1 results."""
from c1 import BASE,grid,selection,protocol,actor,read,save,digest
import torch,eval443
from src.u444 import obs
from src.kinematics import Kinematics
from src.robot import load
from audit444 import replay,inspect_clip

def audit(folder):
    torch.set_num_threads(2)
    spec=protocol()
    expected=read(BASE/'expected.json')
    net=actor()
    refs,origins=grid()
    fk=Kinematics(load())
    counts={}
    delta={}
    longest=0
    hashes={}
    for split in ['prior','novel']:
        out=folder/split
        summary=read(out/'summary.json')
        plan=selection(split)
        assert all(summary[k]==v for k,v in spec.items())
        assert plan==read(out/'plan.json') and digest(out/'plan.json')==summary['plan']
        items=summary['items']
        assert list(plan)==list(items) and eval443.groups(items)==summary['groups']
        results={}
        with torch.inference_mode():
            for i,page in enumerate(eval443.pages(plan,refs)):
                records={}
                for slot,k in page.items():
                    v=items[k]
                    results[k],records[k]=inspect_clip(out,k,plan[k],v,i,slot,origins,fk)
                    ref=expected[k]
                    assert v['slot']==ref['slot'] and v['planned']==ref['planned']
                    assert len(v['outcomes'])==16 and sum(v['outcomes'])==16*v['pass_rate']
                    if any(v[p]!=ref[p] for p in ('outcomes','durations')):
                        delta[k]={p:v[p] for p in ('outcomes','durations')}
                    g=plan[k]['group']
                    c=counts.setdefault(g,[0,0])
                    c[0]+=int(sum(v['outcomes'])>=8)
                    c[1]+=1
                for k,e in replay(net,records,obs).items():
                    assert e<1e-5
                    longest=max(longest,e)
                    results[k]['cmd_error']=e
        assert results.keys()==plan.keys()
        save(out/'audit.json',dict(verified=True,items=results,model=spec['model'],summary=digest(out/'summary.json'),plan=summary['plan'],repetitions=16))
        hashes[split]=digest(out/'audit.json')
    report=dict(verified=not delta and sum(x[1] for x in counts.values())==456,model=spec['model'],hashes=hashes,counts=counts,changed=delta,max_cmd_error=longest)
    save(folder/'acceptance.json',report)
    print(counts,len(delta),longest)
    assert report['verified'],'Review individual changes'
