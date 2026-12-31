"""Paired, matched-origin 3-arm report. No metrics feed back to training."""
import csv,torch
import numpy as np
from movie444 import archives
from eval451 import U,ROOT,F,selection,protocol,read,save,Path,digest,HERE

def initialization():
    def reward(f):
        code=(HERE/f).read_text(encoding='utf8')
        return code[code.index('                    rew,stop,near='):code.index('                    last=foot')]
    assert reward('train445.py')==reward('train450.py')==reward('continue450.py')==reward('train451.py')
    import report450
    return report450.initialization()

def score(tab,t):
    return dict(count=len(tab),passed=sum(v[t]>=8 for v in tab),
        replica=float(np.mean([v[t]/16 for v in tab])),
        completion=float(np.mean([v[t+'_completion'] for v in tab])),
        fraction=float(np.mean([v[t+'_fraction'] for v in tab])),
        gains=[v['id'] for v in tab if v['A']<8<=v[t]],losses=[v['id'] for v in tab if v[t]<8<=v['A']])

def choose(rows):
    ranked=sorted(rows,key=lambda r:(max(r[t] for t in 'ABC')-min(r[t] for t in 'ABC'),abs(r['A_first']-r['C_first'])),reverse=True)
    cuts=[]
    def take(pool):
        for r in pool:
            if r['id'] not in cuts:
                cuts.append(r['id'])
                return
    for cat in list(dict.fromkeys(r['category'] for r in ranked))[:8]:
        take(r for r in ranked if r['category']==cat)
    take(sorted(rows,key=lambda r:r['C_fraction']))
    take(r for r in ranked if r['C']>=8 and r['A']<8)
    take(r for r in ranked if r['B']>=8 and r['A']<8)
    take(r for r in ranked if min(r[t] for t in 'ABC')>=8)
    while len(cuts)<12:take(ranked)
    return cuts

def main():
    torch.set_num_threads(2)
    report=dict(init=initialization(),models={},groups={})
    meta=read(ROOT/'U443/library/manifest.json')
    meta.update(read(F/'manifest.json'))
    plan=selection()
    data={}
    tags=['A','B','C','C480','C1080']
    if read(U/'locked.json')['step']!=1920:tags.append('last')
    if any(v['total']>=319 for v in read(U/'result.json')['checks'].values()):
        if protocol('matchB')['model'] not in {protocol(t)['model'] for t in tags if t!='C480'}:
            tags.append('matchB')
    for tag in tags:
        directory=ROOT/'U450/eval_C' if tag=='C480' else U/('eval_'+tag)
        path,items,s,audit,_=archives(directory)
        expected=read(ROOT/'U450/Cplus/locked.json')['sha256'] if tag=='C480' else protocol(tag)['model']
        assert items==plan and expected==s['model']
        report['models'][tag]=dict(hash=s['model'],path=s['checkpoint'],cmd_error=max(i['cmd_error'] for i in audit['items'].values()))
        data[tag]=s['items']
    ids={'train':('retained','train'),'held':('blind','validation','historical'),'fresh':('fresh',)}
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
        cuts[split]=[r['id'] for r in rows] if split=='fresh' else choose(rows)
        buckets={'all':rows}
        for field in ('group','category'):
            for name in sorted({r[field] for r in rows}):buckets[name]=[r for r in rows if r[field]==name]
        report['groups'][split]={k:{t:score(sub,t) for t in data} for k,sub in buckets.items()}
        for label,bucket in buckets.items():
            c=report['groups'][split][label]['C']
            for prev in ['B','C480']:
                c['gains_vs_'+prev]=[r['id'] for r in bucket if r[prev]<8<=r['C']]
                c['losses_vs_'+prev]=[r['id'] for r in bucket if r['C']<8<=r[prev]]
        print(split,{t:s['passed'] for t,s in report['groups'][split]['all'].items()})
    save(U/'cuts.json',cuts)
    save(U/'report.json',report)
if __name__=='__main__':main()
