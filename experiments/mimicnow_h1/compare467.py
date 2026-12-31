"""Match all 19,200 trajectories per policy and report transitions."""
from eval467 import U,read,save,digest,np,plan,protocol
from movie444 import archives
from compare466 import score
import csv,json

def comparison():
    a,b=[archives(U/m/'eval') for m in ('baseline','selected')]
    assert a[1]==b[1]==plan(None)
    for d,p,s,audit,h in (a,b):
        assert all(s[k]==v for k,v in protocol(d.parent).items())
        assert max(v['cmd_error'] for v in audit['items'].values())<1e-5
    x,y=a[2]['items'],b[2]['items']
    assert list(x)==list(y)==list(a[1])
    table=[]
    for k in x:
        aa,bb=x[k],y[k]
        for attr in ('slot','ref_hash','planned','group','name'):assert aa[attr]==bb[attr]
        table.append(dict(id=k,group=aa['group'],name=aa['name'],slot=aa['slot'],C1=sum(aa['outcomes']),U467=sum(bb['outcomes']),
                          C1_steps=aa['steps'],U467_steps=bb['steps'],planned=aa['planned'],first_C1=int(aa['outcomes'][0]),first_U467=int(bb['outcomes'][0])))
    groups={}
    ids={}
    for part,n in [('old',327),('added',673),('validation',100),('blind',100),('train',1000),('held',200),('all',1200)]:
        keys=[k for k,v in x.items() if v['group']==part or part=='all' or part=='train' and v['group'] in ('old','added') or part=='held' and v['group'] in ('validation','blind')]
        assert len(keys)==n
        ids[part]=keys
        prev=score(x,x,keys);post=score(y,x,keys)
        groups[part]=dict(baseline=prev,selected=post)
        print(part,prev['passed'],post['passed'],len(post['gained']),len(post['lost']),round(post['forgetting_pp'],3),round(prev['replica'],4),round(post['replica'],4))
    o=groups['old']['selected']
    passed=o['retained']>=320 and o['forgetting_pp']<=1 and groups['added']['selected']['passed']>=417
    with (U/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(table[0]));w.writeheader();w.writerows(table)
    save(U/'comparison.json',dict(groups=groups,passed=passed,selected=read(U/'choice.json')['selected'],hashes=[a[4],b[4]],models=[a[2]['model'],b[2]['model']]))
    print('old lost',o['lost'],'gained',o['gained'],'gates',passed)
    # Include improvements, regressions and unresolved failures when available.
    cuts={}
    for group in ('train','validation','blind'):
        selected=[]
        def pick(keys,n):
            pool=[k for k in keys if k not in selected]
            for _ in range(min(len(pool),n)):
                used=[x[k]['name'].split()[0] for k in selected]
                def rank(k):
                    ok=all(bool(r[k]['outcomes'][0])==(r[k]['pass_rate']>=.5) for r in (x,y))
                    return ok,-used.count(x[k]['name'].split()[0]),abs(y[k]['pass_rate']-x[k]['pass_rate']),min(x[k]['steps'],y[k]['steps'])/x[k]['planned']
                k=max(pool,key=rank);selected.append(k);pool.remove(k)
        z=groups[group]['selected']
        if group=='train':
            selected.append('fix_S14')
            pick(o['lost'],1);pick(o['gained'],1)
        pick(z['gained'],5)
        pick(z['lost'],2)
        pick([k for k in ids[group] if max(x[k]['pass_rate'],y[k]['pass_rate'])<.5],2)
        pick([k for k in ids[group] if min(x[k]['pass_rate'],y[k]['pass_rate'])>=.5],12-len(selected))
        pick(ids[group],12-len(selected))
        assert len(selected)==12
        cuts[group]=selected
    save(U/'cuts.json',cuts)
if __name__=='__main__':comparison()
