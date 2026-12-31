"""Audit the selected operating point independently. Do not promote trial weights."""
from defaults466 import select,U,read,save,digest
from compare466 import score,archives
import torch
def main():
    best,options,runs=select()
    n=best['n']
    first,second=U/f'full{n}',U/f'again{n}'
    x,y=[torch.load(d/'policy0036.pt',map_location='cpu',weights_only=True) for d in (first,second)]
    assert x['mode']==y['mode']=='teacher' and x['parent']==y['parent']==read(U/'protocol.json')['model']
    delta={part:max((t-y[part][k]).abs().max().item() for k,t in x[part].items()) for part in ('model','critic')}
    print('delta',delta)
    ref=archives(U/'baseline/eval')
    p=ref[2]['items']
    records=[]
    for f in (first,second):
        if f==second and not any(delta.values()) and read(first/'check0036.json')==read(second/'check0036.json'):break
        _,plan,s,a,h=archives(f/'eval')
        b=s['items']
        assert plan==ref[1] and list(b)==list(p) and s['model']==digest(f/'policy0036.pt')
        assert all(v['slot']==p[k]['slot'] and v['ref_hash']==p[k]['ref_hash'] for k,v in b.items())
        o=score(b,p,list(p)[:327]);new=score(b,p,list(p)[327:])
        passed=o['retained']>=320 and o['forgetting_pp']<=1 and new['passed']>=417
        records.append(dict(name=f.name,old=o,added=new,passed=passed,hashes=h,max_cmd_error=max(v['cmd_error'] for v in a['items'].values())))
        print(o['passed'],o['lost'],o['gained'],o['forgetting_pp'],new['passed'],passed)
    report=dict(n=n,passed=all(r['passed'] for r in records),repeats=best['ids'],tensor_max_abs=delta,
                equal_training_checks=read(first/'check0036.json')==read(second/'check0036.json'),results=records)
    save(U/'final_audit.json',report)
if __name__=='__main__':main()
