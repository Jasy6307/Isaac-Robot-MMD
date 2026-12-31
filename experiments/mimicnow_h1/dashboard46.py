"""Offline, clip-level C1 report with source and quality exports."""
from pool46 import W,read,save,digest,ROOT,np
import csv
from movie444 import archives
from collections import defaultdict,Counter
import json
L=W/'library'
OUT=ROOT.parents[1]/'media/recordings/Anon_H1_U46'
def main():
    db=read(L/'manifest.json')
    labels=dict(train='新增训练',validation='验证',blind='盲测',C1='C1 训练')
    scores={}
    for run in [ROOT/'U453/prior',W/'zero']:
        _,plan,s,a,_=archives(run)
        assert s['model']==read(L/'seal.json')['model']
        for key,v in s['items'].items():
            k=key.split('_')[1]
            if k not in db:continue
            assert k not in scores and v['ref_hash']==db[k]['ref_hash']
            assert v['group']==db[k]['split'] or db[k]['split']=='C1'
            scores[k]=dict(votes=sum(v['outcomes']),completion=v['completed'],progress=v['steps']/v['planned'],failure=' / '.join(v['movie']['fail']) or '通过',first=v['durations'][0],seconds=v['planned']/30,
                cmd_error=a['items'][key]['cmd_error'])
    assert scores.keys()==db.keys()
    rows=[dict(r,**scores[r['id']]) for r in read(L/'features.json')]
    with (W/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    cuts={}
    summary={}
    for g in labels:
        group=[r for r in rows if r['split']==g]
        def stats(t):
            return dict(count=len(t),passed=sum(v['votes']>=8 for v in t),all16=sum(v['votes']==16 for v in t),replica=np.mean([v['votes']/16 for v in t]),progress=np.mean([v['progress'] for v in t]),failure=Counter(v['failure'] for v in t))
        summary[g]=dict(total=stats(group),by_tag={tag:stats([v for v in group if v['category']==tag]) for tag in sorted({v['category'] for v in group})})
        if g=='C1':continue
        selected=[]
        for tag in summary[g]['by_tag']:
            sub=[v for v in group if v['category']==tag]
            # Paired diagnostic examples: a representative success and an early failure when available.
            for success in (True,False):
                opt=[v for v in sub if (v['votes']>=8)==success]
                if opt:
                    chosen=min(opt,key=lambda v:(-v['speed'] if success else v['progress'],v['id']))
                    selected.append(g+'_'+chosen['id'])
        for v in sorted(group,key=lambda v:(abs(v['votes']-8),-v['duration'],v['id'])):
            name=g+'_'+v['id']
            if len(selected)>=20:break
            if name not in selected:selected.append(name)
        cuts[g]=selected
        assert len(set(selected))==20
    save(W/'cuts.json',cuts)
    save(W/'report.json',dict(groups=summary,max_error=max(v['cmd_error'] for v in rows),model=s['model'],seal=digest(L/'seal.json')))
    print([(g,v['total']['passed']) for g,v in summary.items()])
    OUT.mkdir(exist_ok=True)
    template=(__import__('pathlib').Path(__file__).with_name('dashboard46.html')).read_text(encoding='utf8')
    (OUT/'dashboard.html').write_text(template.replace('CLIP_DATA',json.dumps(rows,ensure_ascii=False).replace('<',r'\u003c')),encoding='utf8')
if __name__=='__main__':main()
