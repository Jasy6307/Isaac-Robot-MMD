"""Paired, matched-origin 4-arm report. No metrics feed back to training."""
import csv,torch
import numpy as np
from movie444 import archives
from eval452 import U,ROOT,F,selection,protocol,read,save,Path,digest,HERE

TAGS=['A','B','C450','C452']
def initialization():
    from src.u444 import Policy,NOBS
    from src.u44 import mlp44
    torch.manual_seed(452)
    a=Policy(); a.gain.fill_(1.)
    v=mlp44(NOBS+4,1,'L')
    with torch.no_grad():
        a.net[-1].weight.mul_(.05)
        a.net[-1].bias.zero_()
    init=U/'init.pt'
    state=torch.load(init,map_location='cpu',weights_only=True)
    assert state['parent'] is None and state['seed']==452 and state['step']==0
    for k,net in [('model',a),('critic',v)]:
        assert all(torch.equal(x,state[k][n]) for n,x in net.state_dict().items())
    def reward(f):
        s=(HERE/f).read_text(encoding='utf8')
        return s[s.index('                    rew,stop,near='):s.index('                    last=foot')]
    assert reward('train452.py')==reward('train451.py')==reward('train450.py')
    assert list(read(U/'meta.json').items())==list(read(ROOT/'U450/c_bank/meta.json').items())
    return digest(init)

def score(tab,t):
    return dict(count=len(tab),passed=sum(v[t]>=8 for v in tab),
        replica=float(np.mean([v[t]/16 for v in tab])),
        completion=float(np.mean([v[t+'_completion'] for v in tab])),
        fraction=float(np.mean([v[t+'_fraction'] for v in tab])),
        gains=[v['id'] for v in tab if v['A']<8<=v[t]],losses=[v['id'] for v in tab if v[t]<8<=v['A']])

def choose(rows):
    ranked=sorted(rows,key=lambda r:(max(r[t] for t in TAGS)-min(r[t] for t in TAGS),abs(r['A_first']-r['C452_first'])),reverse=True)
    cuts=[r['id'] for r in ranked if (r['C450']>=8)!=(r['C452']>=8)]
    if len(cuts)>=12:return cuts
    def take(pool):
        for r in pool:
            if r['id'] not in cuts:
                cuts.append(r['id'])
                return
    for cat in list(dict.fromkeys(r['category'] for r in ranked))[:8]:
        if len(cuts)>=8:break
        take(r for r in ranked if r['category']==cat)
    take(sorted(rows,key=lambda r:r['C452_fraction']))
    take(r for r in ranked if r['C452']>=8 and r['A']<8)
    take(r for r in ranked if r['B']>=8 and r['A']<8)
    take(r for r in ranked if min(r[t] for t in TAGS)>=8)
    while len(cuts)<12:take(ranked)
    return cuts

def main():
    torch.set_num_threads(2)
    report=dict(init=initialization(),models={},groups={})
    meta=read(ROOT/'U443/library/manifest.json')
    meta.update(read(ROOT/'U450/fresh/manifest.json'))
    meta.update(read(F/'manifest.json'))
    data={};plan={}
    for prefix in ('','novel_'):
        selected=selection(prefix+'A')
        assert not (plan.keys() & selected.keys())
        plan.update(selected)
        for tag in TAGS:
            run=prefix+tag
            path,items,s,audit,_=archives(U/('eval_'+run))
            assert items==selected and protocol(run)['model']==s['model']
            if prefix:assert s['model']==report['models'][tag]['hash']
            report['models'][run]=dict(hash=s['model'],path=s['checkpoint'],cmd_error=max(i['cmd_error'] for i in audit['items'].values()))
            data.setdefault(tag,{}).update(s['items'])
    assert len(plan)==456
    ids={'train':('retained','train'),'held':('blind','validation','historical'),'fresh':('fresh',),'novel':('novel',)}
    cuts={}
    for split,groups in ids.items():
        rows=[]
        for k,m in plan.items():
            if m['group'] not in groups:continue
            d=meta[k.split('_')[1]]
            r=dict(id=k,group=m['group'],name=m['name'],category=d['category'],steps=data['A'][k]['planned'])
            for t,table in data.items():
                v=table[k]
                assert v['planned']==r['steps'] and v['slot']==data['A'][k]['slot'] and v['ref_hash']==m['ref_hash']
                assert len(v['outcomes'])==16 and sum(v['outcomes'])==16*v['pass_rate']
                r[t]=sum(v['outcomes'])
                r[t+'_completion']=v['completed']
                r[t+'_fraction']=v['steps']/v['planned']
                r[t+'_first']=v['durations'][0]
                r[t+'_fail']='|'.join(v['movie']['fail'])
            rows.append(r)
        with (U/(split+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]))
            w.writeheader();w.writerows(rows)
        cuts[split]=[r['id'] for r in rows] if split in ('fresh','novel') else choose(rows)
        buckets={'all':rows}
        for field in ('group','category'):
            for name in sorted({r[field] for r in rows}):buckets[name]=[r for r in rows if r[field]==name]
        report['groups'][split]={k:{t:score(sub,t) for t in data} for k,sub in buckets.items()}
        for label,bucket in buckets.items():
            c=report['groups'][split][label]['C452']
            for prev in ['B','C450']:
                c['gains_vs_'+prev]=[r['id'] for r in bucket if r[prev]<8<=r['C452']]
                c['losses_vs_'+prev]=[r['id'] for r in bucket if r['C452']<8<=r[prev]]
        print(split,{t:s['passed'] for t,s in report['groups'][split]['all'].items()})
    save(U/'cuts.json',cuts)
    p=read(U/'protocol.json')
    assert p==__import__('train452').RULES
    timing=read(U/'timing.json')
    def count(g,t='C452'):return report['groups'][g]['all'][t]['passed']
    gates={k:count(k)>=p[k] for k in ('train','held','fresh')}
    gates['novel']=count('novel')>=count('novel','A')-p['novel_gap_to_A']
    gates['time']=timing['elapsed_seconds']<=p['max_seconds']
    report.update(gates=gates,passed=all(gates.values()),protocol=p)
    print(gates)
    save(U/'report.json',report)
if __name__=='__main__':main()
