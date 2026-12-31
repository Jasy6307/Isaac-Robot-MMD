"""Finalize U4.6 reference release. Never select on C1 scores."""
from pool46 import *
from select46 import L,targets,protected
import shutil,csv
import c1
from collections import defaultdict
def freeze():
    assert not L.exists()
    old=read(W/'old.json')
    selected=read(W/'selection.json')
    assert len(old)==327 and len(selected)==873 and not old.keys()&selected.keys()
    assert len({v['original']['sha256'] for v in selected.values()})==873
    assert Counter(v['split'] for v in selected.values())==dict(train=673,validation=100,blind=100)
    neighbors=read(W/'neighbors.json')
    history=prior()
    all_sources={v['row']['SHA256'] for v in history.values()}
    train_family,hist_family=protected()
    source={};family={};windows=defaultdict(list)
    for k,v in selected.items():
        assert not set(neighbors[k])&(selected.keys()|history.keys())
        h=v['original']['sha256']
        assert h not in all_sources and v['split']==source.setdefault(h,v['split'])
        assert v['split']==family.setdefault(v['family'],v['split'])
        if v['split']=='blind':assert v['family'] not in hist_family
        if v['split']=='validation':assert v['family'] not in train_family
        for a,b in windows[h]:assert v['first']>b or v['last']<a
        windows[h].append((v['first'],v['last']))
    allitems={**old,**selected}
    assert len({v['ref_hash'] for v in allitems.values()})==1200
    L.mkdir()
    out=L/'refs'
    out.mkdir()
    training=L/'train'
    training.mkdir()
    plan={};meta={};splits=defaultdict(list);clips=[];tab=[]
    for k,v in allitems.items():
        orig=v['original'];g=v['split']
        assert digest(LIB/orig['bvh'])==orig['sha256'] and digest(LIB/orig['normalized'])==v['input_hash']
        assert not v['qa']['warnings']
        src=Path(v.pop('path'))
        dst=out/(k+'.npz')
        shutil.copyfile(src,dst)
        assert digest(src)==digest(dst)==v['ref_hash']
        splits[g].append(k)
        v.update(path=dst.relative_to(L).as_posix())
        if k in selected:plan[g+'_'+k]=dict(path=v['path'],name=v['name'],ref_hash=v['ref_hash'],group=g)
        if g in ('C1','train'):
            key=(('fix_' if v['group']=='retained' else 'new_') if g=='C1' else 'new_')+k
            meta[key]=dict(name=v['name'],group=v.get('group','train'),native_steps=v['native_steps'],hash=v['ref_hash'])
            with np.load(dst,allow_pickle=False) as f:clips.append(f['x'])
        q=v['qa']
        tab.append(dict(id=k,split=g,dataset=orig['dataset'],source=v['source'],title=v['name'],category=v['tag'],cluster=v.get('cluster',''),
                        first=v['first'],last=v['last'],fps=orig['raw_fps'],steps=v['native_steps'],braking=q['tail_steps'],
                        **v['features'],slip=q['native_slip_mps'],sole_cm=q['native_rms_cm'],id_rate=q['native_id'],
                        collision_mm=q['max_depth_mm'],root_cm=q['root_shift_cm'],wrist_cm=q['wrist_rms_cm'],sha256=v['ref_hash']))
    assert len(plan)==873 and len(meta)==len(clips)==1000
    arr=np.concatenate(clips)
    assert arr.shape[1]==80 and np.isfinite(arr).all()
    np.savez_compressed(training/'references.npz',x=arr,lengths=np.array(list(map(len,clips))))
    save(training/'meta.json',meta)
    save(training/'seal.json',{f:digest(training/f) for f in ['references.npz','meta.json']})
    save(L/'manifest.json',allitems)
    save(L/'split.json',splits)
    save(L/'eval.json',plan)
    save(L/'features.json',tab)
    with (L/'catalog.csv').open('w',encoding='utf-8-sig',newline='') as f:
        a=csv.DictWriter(f,fieldnames=list(tab[0]))
        a.writeheader();a.writerows(tab)
    stats={g:dict(count=len(ids),categories=Counter(allitems[k]['tag'] for k in ids),sources=len({allitems[k]['original']['sha256'] for k in ids}),
          dataset=Counter(allitems[k]['original']['dataset'] for k in ids),
          families=len({allitems[k].get('family','') for k in ids}),samples=sum(allitems[k]['samples'] for k in ids),
          seconds=sum(allitems[k]['native_steps'] for k in ids)/30) for g,ids in splits.items()}
    stats['C1'].pop('families')
    save(L/'stats.json',stats)
    files={p.relative_to(L).as_posix():digest(p) for p in sorted(L.rglob('*')) if p.is_file()}
    seal=dict(schema='U46.1',model=c1.protocol()['model'],files=files,shape=list(arr.shape),targets=targets,
              inputs={name:digest(W/name) for name in ['pool.json','extra.json','neighbors.json','selection.json','old.json']},
              scripts={f:digest(HERE/f) for f in ['pool46.py','compare46.py','audit46.py','select46.py','freeze46.py','eval46.py']})
    save(L/'seal.json',seal)
    print(digest(L/'seal.json'),stats)
def verify():
    seal=read(L/'seal.json')
    for base,group in [(L,'files'),(HERE,'scripts'),(W,'inputs')]:
        for name,h in seal[group].items():assert digest(base/name)==h,name
    with np.load(L/'train/references.npz') as f:
        lengths,x=f['lengths'],f['x']
    ids=read(L/'split.json')
    assert len(lengths)==1000 and list(x.shape)==seal['shape']
    for k,block in zip(ids['C1']+ids['train'],np.split(x,lengths.cumsum()[:-1]),strict=True):
        with np.load(L/'refs'/(k+'.npz')) as a:assert np.array_equal(a['x'],block)
    with np.load(c1.BASE/'train/references.npz') as f:
        assert np.array_equal(f['x'],x[:sum(lengths[:327])]) and np.array_equal(f['lengths'],lengths[:327])
    print('verified',len(seal['files']),x.shape)
if __name__=='__main__':
    if '--freeze' in sys.argv:freeze()
    verify()
