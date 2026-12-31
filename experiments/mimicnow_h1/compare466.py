"""Compare the predeclared 36-round interventions by motion, never on held-out results."""
from profile466 import U,np,read,digest,measure,save,HERE
from movie444 import archives
from pathlib import Path
import csv,sys

def score(rows,prior,keys):
    before=np.array([prior[k]['pass_rate'] for k in keys])
    after=np.array([rows[k]['pass_rate'] for k in keys])
    lost=[k for k in keys if rows[k]['pass_rate']<.5<=prior[k]['pass_rate']]
    gained=[k for k in keys if prior[k]['pass_rate']<.5<=rows[k]['pass_rate']]
    return dict(passed=int((after>=.5).sum()),n=len(keys),replica=float(after.mean()),retained=int(((before>=.5)&(after>=.5)).sum()),
        lost=lost,gained=gained,forgetting_pp=float(100*np.maximum(0,before-after).mean()),
        progress=float(np.mean([rows[k]['steps']/rows[k]['planned'] for k in keys])))

def compare(names):
    protocol=read(U/'protocol.json')
    expected=read(U/'history.json')
    ref=archives(U/'baseline/eval')
    initial=ref[2]['items']
    assert list(initial)==list(expected)
    keys=list(initial)
    old=keys[:327];added=keys[327:]
    assert len(added)==673
    changed=[k for k in keys if expected[k]['outcomes']!=initial[k]['outcomes']]
    # Page padding differs from U453/U46. Use the new baseline measured on the
    # same layout as the interventions, disclosing all per-position changes.
    assert all(expected[k]['pass_rate']==initial[k]['pass_rate'] for k in keys)
    report=dict(baseline=dict(old=score(initial,initial,old),added=score(initial,initial,added)),changed=changed,trials={})
    report['duration_changes']=[k for k in keys if expected[k]['durations']!=initial[k]['durations']]
    table={k:dict(id=k,group=initial[k]['group'],name=initial[k]['name'],C1=sum(initial[k]['outcomes'])) for k in keys}
    for name in names:
        folder=U/name
        f,p,s,a,h=archives(folder/'eval')
        assert p==ref[1] and s['model']==digest(folder/'policy0036.pt')
        train=measure(folder)
        assert train['rounds']==protocol['trial']
        records=s['items']
        for k in keys:
            assert records[k]['slot']==initial[k]['slot'] and records[k]['ref_hash']==initial[k]['ref_hash']
            table[k][name]=sum(records[k]['outcomes'])
        o=score(records,initial,old);n=score(records,initial,added)
        eligible=o['retained']>=protocol['min_retained'] and o['forgetting_pp']<=protocol['max_forgetting_pp'] and n['passed']>=protocol['min_added']
        value=n['passed']-2*len(o['lost'])
        report['trials'][name]=dict(training=train,old=o,added=n,eligible=eligible,score=value,
            model=s['model'],audit=h['audit'],max_cmd_error=max(v['cmd_error'] for v in a['items'].values()))
        print(name,o['passed'],len(o['lost']),round(o['forgetting_pp'],3),n['passed'],len(n['gained']),len(n['lost']),eligible,value)
    trials=report['trials']
    assert len(set(t['training']['n'] for t in trials.values()))==1
    rank=[k for k,v in trials.items() if v['eligible']]
    report['winner']=max(rank,key=lambda k:(trials[k]['score'],trials[k]['old']['retained'],trials[k]['training']['sps'])) if rank else None
    with (U/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(table[keys[0]]))
        w.writeheader();w.writerows(table.values())
    save(U/'comparison.json',report)
    print('winner',report['winner'])
if __name__=='__main__':compare(sys.argv[1:])
