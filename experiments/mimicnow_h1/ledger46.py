"""Read-only review of each window and source, including unsuccessful conversions."""
from pool46 import *
from select46 import clean,protected
import csv,json
def main():
    pool=read(W/'pool.json')
    windows={**pool,**read(W/'backup.json')}
    eligible=read(W/'candidates.json')
    dedup=clean(eligible)
    picks=read(W/'selection.json')
    assert picks.keys()<=dedup.keys()
    old=prior()
    near=read(W/'neighbors.json')
    rows=[]
    exceptions=set(re.findall(r'([MR]\d{4}) EXCEPTION',(ROOT/'U46_resume.log').read_text(encoding='utf8',errors='ignore')))
    for k,d in windows.items():
        r=d['row']
        f=W/'qa'/(k+'.json')
        status='未完成'
        a=read(f) if f.is_file() else {}
        if not a:
            assert k in exceptions,k
            status='求解失败或无连续支撑'
        elif a['status']!='ok':status='物理质检未过'
        elif set(near[k]) & old.keys():status='近似历史'
        elif k not in eligible:status='信号或静止'
        elif k not in dedup:status='相似或场景依赖'
        elif k not in picks:status='合格备选'
        else:status=picks[k]['split']
        rows.append(dict(id=k,dataset=r['动作库'],source=r['编号'],family=d['family'],first=d['first'],last=d['last'],status=status,initial=r['爱音初筛'] if k.startswith('M') else '另选片段',attempts=json.dumps(a.get('attempts',{}),ensure_ascii=False),neighbors=' '.join(near[k]),sha256=r['SHA256']))
    with (W/'screening.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
    summary=dict(outcomes=Counter(r['status'] for r in rows),picked=Counter(r['initial'] for r in rows if r['id'] in picks),
      versions=Counter(d['run'] for d in picks.values()),families={})
    for g in ('train','validation','blind'):
        sub=[d for d in picks.values() if d['split']==g]
        summary['families'][g]=dict(families=len(set(d['family'] for d in sub)),clusters=len(set(d['cluster'] for d in sub)),max_family=Counter(d['family'] for d in sub).most_common(3))
    save(W/'screening.json',summary)
    print(summary)
if __name__=='__main__':main()
