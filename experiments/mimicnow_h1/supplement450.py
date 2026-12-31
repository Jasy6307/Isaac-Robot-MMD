"""Fill missing jumping slots from an ordered queue. No policy results."""
import fresh450 as f
from prep443 import read,save,digest,LIB,rows,ROOT,np,batch
from pathlib import Path
U=f.U

def main():
    extra='Quail_FR SlideFeet_FR Crouched_FR Balance_FR Penguin_SR Zombie_FR OnToesCrouched_FR WiggleHips_FR'.split()
    src=read(U/'sources.json')
    prior=read(ROOT/'U443/sources.json')
    seen={d['row']['SHA256'] for d in [*src.values(),*prior.values()]}
    pool={r['编号']:r for r in rows(LIB/'unique.csv') if r['项目用途']=='新增' and r['SHA256'] not in seen}
    supplemental={}
    for name in extra:
        r=pool[name]
        assert digest(LIB/r['BVH相对路径'])==r['SHA256']
        p=LIB/r['归一化相对路径']
        i=int(r['选段起点30Hz']);n=round(30*float(r['选段秒数']))
        with np.load(p) as a:
            ix=a['source_indices']
            first,last=int(ix[i]),int(ix[i+n])
        family=name.rsplit('_',1)[0]
        supplemental[f'Z{len(supplemental)+51:03}']=dict(row=r,group='fresh',category='高速移动',start=i,steps=n,input_hash=digest(p),
            name='高速移动 '+name,first=first,last=last,new_family=not any(d['row']['编号'].rsplit('_',1)[0]==family for d in prior.values()))
    save(U/'extra.json',supplemental)
    batch(f.job,list(supplemental.items()),3)

def seal():
    assert not (U/'seal.json').exists()
    src={**read(U/'sources.json'),**read(U/'extra.json')}
    plan={};meta={}
    def take(k,d):
        path=U/'accepted'/(k+'.json')
        if k in meta or not path.exists():return
        m=read(path)
        assert not m['qa']['warnings'] and digest(Path(m['path']))==m['ref_hash'] and m['source']==d['row']['SHA256']
        plan['fresh_'+k]=dict(path=m['path'],ref_hash=m['ref_hash'],group='fresh',name=d['name'])
        meta[k]=dict(**d,qa=m['qa'],native_steps=d['steps'])
    for cat in f.families:
        for k,d in src.items():
            if d['category']==cat:take(k,d)
            if sum(v['category']==cat for v in meta.values())>=6:break
    for k in [*read(U/'extra.json'),*src]:
        if len(meta)==24:break
        take(k,src[k])
    assert len(meta)==len({m['row']['SHA256'] for m in meta.values()})==24
    save(U/'manifest.json',meta);save(U/'plan.json',plan)
    save(U/'seal.json',{name:digest(U/name) for name in ['manifest.json','sources.json','extra.json','plan.json']})
    print('sealed',list(meta))
if __name__=='__main__':
    import sys
    if '--seal' in sys.argv:seal()
    else:main()
