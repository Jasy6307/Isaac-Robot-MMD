"""Seal the reference-only selection before any actor evaluation."""
from repair473 import *
from concurrent.futures import ProcessPoolExecutor
def test(k):
    orig,n,v=initial(k)
    f=D/'fixed'/(k+'.npz')
    info=read(f.with_suffix('.json'))
    assert digest(f)==info['hash'] and info['source']==v['ref_hash']
    x=np.load(f)['x']
    air=np.load(D/'rt'/f'{k}.npz')['flight']
    z=qa.geometry(x[:n].astype(float))[2][...,2].min((1,2))
    assert np.array_equal(z>.01,air)
    a=qa.inspect(x,orig)
    assert not a['issues']
    path=D/'refs'/f'{k}.npz'
    np.savez(path,x=x,flight=air)
    assert np.array_equal(np.load(path)['x'],x)
    return k,dict(path=str(path),ref_hash=digest(path),source=v['ref_hash'],old=qa.inspect(orig.astype('f'),orig),
                  new=a,steps=info['steps'],peak=float(z.max()))
if __name__=='__main__':
    assert __debug__ and not (D/'lock.json').exists()
    a=read(D/'pool.json')
    used=forbidden()
    eligible=[];reject={}
    for k,d in a.items():
        if not d['explicit']:continue
        f=D/'fixed'/f'{k}.json'
        if not f.exists():
            err=next((D/'errors').glob(k+'*.txt'))
            reject[k]=err.read_text().splitlines()[-1];continue
        issues=read(f)['qa']['issues']
        if issues:reject[k]=issues;continue
        if 'box jump' in d['row']['描述'].lower():reject[k]='box';continue
        assert digest(LIB/d['row']['BVH相对路径'])==d['row']['SHA256'] not in used
        eligible.append(k)
    chosen=[]
    for lib,count in [('100STYLE',16),('CMU',48)]:
        avail=[k for k in eligible if a[k]['row']['动作库']==lib]
        for _ in range(min(count,48-len(chosen),len(avail))):
            def score(k):
                v=a[k]
                return (sum(a[j]['family']==v['family'] for j in chosen),
                        sum(a[j]['row']['描述']==v['row']['描述'] for j in chosen),
                        sum(int(a[j]['peak']*10)==int(v['peak']*10) for j in chosen),k)
            k=min(avail,key=score);avail.remove(k);chosen.append(k)
    assert len(set(a[k]['row']['SHA256'] for k in chosen))==len(chosen)==48
    print(len(eligible),Counter(a[k]['family'] for k in chosen),flush=True)
    (D/'refs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:results=dict(pool.map(test,sorted(chosen)))
    plan={}
    for k,v in results.items():
        r=a[k]['row']
        plan['jump_'+k]=dict(path=v['path'],ref_hash=v['ref_hash'],group=r['动作库'],name=r['编号']+' · '+r['描述'])
    old=ROOT/'U470/paired/repaired/eval/plan.json'
    for k,v in read(old).items():
        assert digest(Path(v['path']))==v['ref_hash']
        plan[k]=dict(v,group='prior')
    assert len(plan)==70
    save(D/'lock.json',dict(plan=plan,quality=results,screen=digest(D/'pool.json'),rejected=reject,reserve=sorted(set(eligible)-set(chosen))))
    for side in ('old','new'):
        print(side,sum(not v[side]['issues'] for v in results.values()),sum(len(v[side]['failed']) for v in results.values()))
