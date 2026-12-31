"""Paired descriptive statistics; 16 origins are not 16 independent motions."""
from eval473 import ARMS,U,save,read,np,digest
import csv
def table(key):
    with (U/(key+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def keyed(rows,accept,metric,index):
    out={arm:{} for arm in ARMS}
    for v in rows:
        if accept(v):
            key=(v['id'],int(v[index]))
            assert key not in out[v['variant']]
            out[v['variant']][key]=metric(v)
    return out
def stats(out):
    ids=sorted(set.intersection(*(set(d) for d in out.values())))
    x=np.array([[out[a][k] for k in ids] for a in ARMS])
    return dict(count=len(ids),mean=x.mean(1).tolist(),median=np.median(x,axis=1).tolist(),
                paired_delta_median=np.median(x-x[0],axis=1).tolist())
peaks=table('peaks')
assert len(peaks)==4480
summary=dict(arms=ARMS,hashes={k:digest(U/(k+'.csv')) for k in ('peaks','comparison','impulses','substeps')})
for lib in ('CMU','100STYLE','high'):
    rows=[v for v in peaks if v['group']==lib or (lib=='high' and v['group']!='prior' and float(v['reference_m'])>.1)]
    data={}
    for key in ['reached','full','clear','half','passed']:
        data[key]=[sum(v['variant']==a and v[key]=='True' for v in rows) for a in ARMS]
    for key in ('reference_m','actual_m'):
        data[key]=stats(keyed(rows,lambda v:v['full']=='True',lambda v:float(v[key]),'replica'))
    summary[lib]=data
    print(lib,data['actual_m'])
for phase in ('push','landing'):
    summary[phase]=stats(keyed(table('impulses'),lambda v:v['id'].startswith('jump_') and v['phase']==phase and v['high']=='True',
                                  lambda v:float(v['left'])+float(v['right']),'index'))
    print(phase,summary[phase])
save(U/'paired_stats.json',summary)
