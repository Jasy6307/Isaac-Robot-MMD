"""Compare first-step chronology, common windows and repeated diagnostic runs."""
from pathlib import Path
import json
import numpy as np
import torch
from balance43_probe import OUT,BASE
from src.motion_library import digest

HERE=Path(__file__).resolve().parent
keys=['D01','D02','D03','D04']
groups=['swap','features','isolate']
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def checked(g):
    r=read(OUT/g/'checked.json')
    assert r['source']==digest(OUT/g/'result.json')
    assert r['script']==digest(HERE/'balance43_check.py')
    return r
def main():
    runs={g:checked(g) for g in groups}
    sources={g:digest(OUT/g/'checked.json') for g in groups}
    results={}
    data={}
    totals={}
    cols=runs['features']['fields']
    for name,r in runs.items():
        assert r['fields']==cols
        for case,records in r['cases'].items():
            tag=name+'/'+case
            results[tag]=dict(steps=[records[k]['steps'] for k in keys],
                    active=sum(min(records[k]['steps'],120) for k in keys),
                    measured=sum(records[k]['steps'] for k in keys),
                    passed=sum(records[k]['passed'] for k in keys),
                    early_mean_xy_cm=float(np.mean([records[k]['first20_xy_cm'] for k in keys])),
                    early_mean_arm_deg=float(np.mean([records[k]['first20_arm_deg'] for k in keys])),
                    clips={k:{p:t for p,t in records[k].items() if p!='rows'} for k in keys})
            data[tag]={k:records[k]['rows'] for k in keys}
    for name in ('native','twist','twistPos'):
        tests={}
        for k in keys:
            a,b=[torch.load(OUT/g/(name+'_'+k+'.pt'),map_location='cpu',weights_only=True) for g in groups[1:]]
            assert len(a['s1'])==len(b['s1'])
            tests[k]=dict(identical=all(torch.equal(a[j],b[j]) for j in ['s1','contact','target']),
                          peak_xy_difference_cm=float(torch.linalg.norm(a['s1'][:,:,:2]-b['s1'][:,:,:2],dim=-1).max()*100))
        totals[name]=tests
    refs=read(BASE/'inputs/manifest.json')
    gate={}
    for k in keys:
        x=np.load(BASE/'inputs'/(k+'.npz'))['x']
        q=np.rad2deg(x[:,[33,46]])
        gate[k]=dict(first_deg=q[0].tolist(),min_max_abs_deg=float(abs(q).max(1).min()))
        # An example guard, never written back to the actor or bound to a default.
        assert (abs(q).max(1)>1.).all()
    sensitivity=read(OUT/'sensitivity.json')
    assert sensitivity['dance_manifest_sha256']==digest(BASE/'inputs/manifest.json')
    for split in ['augmented750','unseen16']:
        a=sensitivity['distribution'][split]['all_rows']['twist_wrist_deg']
        gate[split]=max(abs(v[f]) for k,v in a.items() if 'forearm_twist' in k for f in ['min','max'])
        assert gate[split]<1.
    report=dict(sources=sources,excluded={g:r['excluded'] for g,r in runs.items()},
                total=sum(len(r['rows'])*4 for r in (read(OUT/g/'result.json') for g in groups)),
                included=len(results)*4,repeat=totals,one_degree_gate_check=gate,results=results,
                max_cpu_target_diff_rad=max(v['replay_max_rad'] for s in results.values() for v in s['clips'].values()))
    packet=dict(names={k:refs[k]['name'] for k in keys},fields=cols,trials=data,
                passes={t:{k:c['passed'] for k,c in r['clips'].items()} for t,r in results.items()})
    tpl=(HERE/'balance43_plot.html').read_text(encoding='utf8')
    assert tpl.count('/*MEASURED*/')==1
    page=tpl.replace('/*MEASURED*/',json.dumps(packet,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    (OUT/'index.html').write_text(page,encoding='utf8')
    report['page_sha']=digest(OUT/'index.html')
    (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    print(report['total'],report['included'],report['max_cpu_target_diff_rad'],totals,gate)
if __name__=='__main__':
    main()
