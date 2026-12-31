"""Match all 19,200 trajectories per policy and report transitions."""
from eval468 import U,read,save,digest,np,plan,protocol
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
        table.append(dict(id=k,group=aa['group'],name=aa['name'],slot=aa['slot'],U467=sum(aa['outcomes']),U468=sum(bb['outcomes']),
                          U467_steps=aa['steps'],U468_steps=bb['steps'],planned=aa['planned'],first_U467=int(aa['outcomes'][0]),first_U468=int(bb['outcomes'][0])))
    groups={}
    ids={}
    for part,n in [('old',327),('added',673),('validation',100),('blind',100),('train',1000),('held',200),('all',1200)]:
        keys=[k for k,v in x.items() if v['group']==part or part=='all' or part=='train' and v['group'] in ('old','added') or part=='held' and v['group'] in ('validation','blind')]
        assert len(keys)==n
        ids[part]=keys
        prev=score(x,x,keys);post=score(y,x,keys)
        groups[part]=dict(baseline=prev,selected=post)
        print(part,prev['passed'],post['passed'],len(post['gained']),len(post['lost']),round(post['forgetting_pp'],3),round(prev['replica'],4),round(post['replica'],4))
    for part in ('train','held'):
        for label in ('单脚支撑','跳跃与落地','落脚制动','高速移动'):
            keys=[k for k in ids[part] if label in x[k]['name']]
            groups[part+label]=dict(baseline=score(x,x,keys),selected=score(y,x,keys))
            print(part,label,len(keys),groups[part+label]['baseline']['passed'],groups[part+label]['selected']['passed'])
    o=groups['train']['selected']
    passed=len(o['lost'])<=5 and o['forgetting_pp']<=1 and o['passed']>=groups['train']['baseline']['passed']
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
        for label in ('跳跃与落地','单脚支撑','落脚制动'):
            pool=[k for k in ids[group] if label in x[k]['name']]
            pick([k for k in pool if k in z['gained']],2)
            pick([k for k in pool if k in z['lost']],1)
            pick(pool,max(0,(4 if label=='跳跃与落地' else 3)-len(set(pool)&set(selected))))
        pick(z['lost'],1)
        pick(z['gained'],12-len(selected))
        pick(ids[group],12-len(selected))
        if group=='train':
            # Include a high jump failure alongside the smaller hops.
            selected[3]='new_M0077'
        assert len(selected)==12
        cuts[group]=selected
    save(U/'cuts.json',cuts)
if __name__=='__main__':comparison()
