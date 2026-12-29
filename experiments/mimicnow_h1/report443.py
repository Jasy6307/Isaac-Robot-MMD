"""Summarize all paired results, preserving direction of every change."""
from bank44 import ROOT,read,digest,save,np
from collections import Counter
import csv
U=ROOT/'U443'
L=U/'library'
E=U/'eval'
def result():
    lib=read(L/'manifest.json')
    summary=read(E/'summary.json')
    check=read(E/'audit.json')
    assert check['verified'] and check['summary']==digest(E/'summary.json')
    seal=read(L/'seal.json')
    for k,v in seal['inputs'].items():assert digest(U/k)==v
    assert summary['model']==seal['frozen_model']
    rec=[]
    for k,m in lib.items():
        hist=m['category']=='历史'
        left,right=('old_','fix_') if hist else ('raw_','new_')
        row=dict(key=k,name=m['name'],role=m['group'],category=m['category'],source=m['source'],
                 pilot=m['pilot'],old_ref=m['previous_hash'],new_ref=m['ref_hash'],phase='history' if hist else 'fresh')
        for prefix,name,meta in [(left,'a_',m['previous_qa']),(right,'b_',m['qa'])]:
            v=summary['items'][prefix+k]; vv=check['items'][prefix+k]
            row.update({name+'pass':int(sum(v['outcomes'])),name+'first':v['movie']['passed'],
                     name+'done':int(sum(not o for o in v['terminated'])),name+'active':v['steps']/v['planned'],
                     name+'xy_cm':100*v['xy'],name+'q_deg':v['q'],name+'warn':'|'.join(meta['warnings']),
                     name+'slip_cms':100*meta['slip_mps'],name+'id':meta['id_feasible'],
                     name+'sole_cm':meta['sole_rms_cm'],name+'wrist_cm':meta['wrist_rms_cm']})
            for reason in ['termination','finish','tracking']:
                row[name+reason]=sum(reason in f for f in vv['reasons'])
        rec.append(row)
    def calc(rows):
        x=dict(n=len(rows))
        for p in ['a_','b_']:
            for k in ['pass','done','active','xy_cm','q_deg','slip_cms','sole_cm','id','wrist_cm']:
                x[p+k]=float(np.mean([r[p+k] for r in rows]))/(16 if k in ('pass','done') else 1)
            for k in ['termination','finish','tracking']:
                x[p+k]=sum(r[p+k] for r in rows)
            x[p+'majority']=sum(r[p+'pass']>=8 for r in rows)
            x[p+'all16']=sum(r[p+'pass']==16 for r in rows)
            x[p+'qa']=sum(not r[p+'warn'] for r in rows)
        x['gains']=[r['key'] for r in rows if r['a_pass']<8<=r['b_pass']]
        x['losses']=[r['key'] for r in rows if r['b_pass']<8<=r['a_pass']]
        return x
    blocks={'all':rec,'pilot':[r for r in rec if r['pilot']]}
    for f in ('phase','role','category'):
        for g in dict.fromkeys(r[f] for r in rec):
            blocks[g]=[r for r in rec if r[f]==g]
    blocks['blind_legacy']=[r for r in rec if r['role'] in ('historical','diagnostic')]
    blocks['train_total']=[r for r in rec if r['role'] in ('retained','train')]
    groups={k:calc(data) for k,data in blocks.items()}
    for k,r in groups.items():
        print(k,r['n'],r['a_majority'],r['b_majority'],round(100*r['b_done'],1),len(r['gains']),len(r['losses']),flush=True)
    save(U/'comparison.json',dict(audit=digest(E/'audit.json'),seal=digest(L/'seal.json'),groups=groups))
    with (U/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rec[0]))
        w.writeheader();w.writerows(rec)
if __name__=='__main__':result()
