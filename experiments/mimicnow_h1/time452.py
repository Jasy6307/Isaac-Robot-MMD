"""Compare independent scratch runs at the same round numbers, including inline checks."""
from time451 import stamp,score,read,save,digest,ROOT,np
import json
D,P,Q=(ROOT/k for k in ['U452','U450','U451'])
def main():
    old=read(Q/'time.json')
    historical=old['historical']
    prev=old['rows'][-1]['cumulative']
    pro=read(D/'progress.json')
    stamps=sorted(stamp(f) for f in D.glob('pid_*.txt'))
    rows=[]
    start=stamps[0]
    elapsed=0.
    for i in [*range(48,481,48),*range(600,1921,120)]:
        if str(i) not in pro['checks']:break
        ck=D/f'policy{i:04}.pt'
        end=stamp(ck)
        start=max([start]+[s for s in stamps if s<end])
        assert end>start
        elapsed+=end-start
        start=end
        f=f'check{i:04}.json'
        a=read((P/'C' if i<=144 else P/'Cplus' if i<=480 else Q)/f)
        b=read(D/f)
        assert list(a)==list(b) and len(b)==327
        assert score(b)['total']==pro['checks'][str(i)]['total']
        rows.append(dict(step=i,c450=score(a),c452=score(b),elapsed=elapsed))
    print(rows[-1])
    if not (D/'locked.json').exists():return
    lock=read(D/'locked.json')
    result=read(D/'result.json')
    assert len(rows)==22 and digest(D/'policy1920.pt')==lock['sha256']
    slots=np.zeros((327,3),dtype=np.int64)
    for i,line in enumerate((D/'coverage.jsonl').read_text().splitlines(),1):
        v=json.loads(line)
        a=np.array(v['slots'])
        assert v['step']==i and a.shape==slots.shape and a.sum()==22016*24 and a.min()>=0
        slots+=a
    assert i==1920 and slots.sum()==1014497280 and min(slots.sum(1))>0
    base=historical['A']['seconds']
    times=dict(A=base,B=base+historical['B']['seconds'],C450=prev,C452=elapsed)
    report=dict(rows=rows,elapsed_seconds=elapsed,launches=len(stamps),times=times,
        saving_pct={k:100*(1-elapsed/t) for k,t in times.items()},samples=int(slots.sum()),
        min_per_motion=int(min(slots.sum(1))),sps=result['sps'],min_free_pct=result['free_pct'],
        effective_sps=slots.sum()/elapsed)
    save(D/'timing.json',report)
    print(times,report['saving_pct'])
if __name__=='__main__':main()
