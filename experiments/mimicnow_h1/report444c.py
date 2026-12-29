"""Paired results on revised and legacy clips. No checkpoint selection."""
from eval444c import U,protocol,selection,read,save,digest,ROOT
from report444 import paired,aggregate
import numpy as np,csv
from pathlib import Path
def run():
    base,final=[read(U/t/'audit.json') for t in ('before','final')]
    for tag,a in zip(('before','final'),(base,final)):
        assert a['model']==protocol(tag)['model'] and a['verified']
        assert digest(U/tag/'summary.json')==a['summary']
    plan=selection()
    manifest=read(ROOT/'U443/library/manifest.json')
    groups={}
    for n in [80,160,240]:
        r=read(U/str(n)/'result.json')
        assert digest(Path(r['selected']['file']))==r['selected']['sha256']
        for k,m in read(U/str(n)/'meta.json').items():
            if m['group']=='added':groups[k]=str(n)
    rows=[]
    for k,v in plan.items():
        mid=k.split('_')[1]
        m=manifest[mid]
        group=groups.get(k,k.split('_')[0] if not k.startswith('new_') else 'pilot')
        from unittest.mock import patch
        import report444
        with patch.object(report444,'BASE',U):
            # paired() expects the historical directory to be named eval; compute directly below.
            a,b=[s['items'][k] for s in (base,final)]
            assert a['ref_hash']==b['ref_hash']==v['ref_hash'] and a['slot']==b['slot']
            common=np.minimum(a['durations'],b['durations'])
            ref=report444.reference(v)[1:]
            row=dict(key=k,id=mid,name=m['name'],group=group,category=m['category'],common_fraction=float(np.mean(common)/len(ref)))
            states=[]
            for side,tag,item in [('a','before',a),('b','final',b)]:
                vals=report444.measure(U/tag,k,item,ref,common)
                row.update({side+'_'+q:v for q,v in vals.items()})
                with np.load(U/tag/(k+'.npz')) as f:
                    states.append((f['x'][1:],f['force'],f['origins']))
            assert np.array_equal(states[0][2],states[1][2])
            t=min(common[0],m['native_steps'])
            high=ref[:t,11]<=np.cos(np.deg2rad(15))
            # Matched window after target swing -> support. Use the first three frames.
            from bank44 import features
            h=features(report444.reference(v))[:,348:372].reshape(-1,2,4,3)[...,2].min(2)
            land=np.zeros(t,bool)
            for j in range(3,t):
                if ((h[j+1]<.01)&(h[j]>=.01)&(h[j-3:j+1].max(0)>.02)).any():land[j:j+3]=True
            row.update(high=int(high.sum()),land=int(land.sum()))
            for side,(x,_,_) in zip('ab',states):
                angle=np.rad2deg(np.arccos((x[:t,9:12]*ref[:t,9:12]).sum(1).clip(-1,1)))
                vel=np.linalg.norm(x[:t,12:14]-ref[:t,12:14],axis=1)
                row[side+'_tilt_sum']=float(angle[high].sum())
                row[side+'_land_sum']=float(vel[land].sum())
            row['delta']=(row['b_passes']-row['a_passes'])/16
            row['gained']=int(row['b_passes']>=8>row['a_passes'])
            row['lost']=int(row['a_passes']>=8>row['b_passes'])
            rows.append(row)
    with (U/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    totals={}
    for group in ['old','fix','pilot','80','160','240','327']:
        part=[r for r in rows if (r['group']!='old' if group=='327' else r['group']==group)]
        g=totals[group]=aggregate(part)
        for event,col in [('high','tilt_sum'),('land','land_sum')]:
            g[event]=sum(r[event] for r in part)
            for side in 'ab':g[side+'_'+event]=sum(r[side+'_'+col] for r in part)/max(1,g[event])
        print(group,g['n'],g['a_majority'],g['b_majority'],g['positive_drop'],g['b_failed'])
    assert totals['327']['n']==327
    save(U/'report.json',totals)
    clips=['fix_C12','fix_A17','new_N106']
    for stage in ['80','160','240']:
        sub=[r for r in rows if r['group']==stage]
        for pick in [lambda r:r['gained'],lambda r:r['high']>15,lambda r:r['land']>3,lambda r:r['b_passes']<8]:
            options=[r for r in sub if r['key'] not in clips and pick(r)]
            if options:clips.append(max(options,key=lambda r:r['high']+r['land'])['key'])
    save(U/'clips.json',clips)
if __name__=='__main__':run()
