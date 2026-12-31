"""Certify on the serialized arrays, preserving a separate source and audit."""
from quality470 import *
from concurrent.futures import ProcessPoolExecutor
def test(args):
    folder,k,path=args
    ref,n,v=original(k)
    x=pack(np.load(path))
    new=inspect(x,ref)
    old=inspect(ref.astype('f'),ref)
    src=L/v['path']
    with np.load(src) as a:
        flight=a['flight']
        assert np.array_equal(flight,geometry(x[:n].astype(float))[2][...,2].min((1,2))>.01)
    file=folder/(k+'.npz')
    np.savez(file,x=x,flight=flight)
    with np.load(file) as check:assert np.array_equal(x,check['x'])
    return k,dict(path=str(file),ref_hash=digest(file),source=str(src),source_hash=digest(src),candidate=str(path),
                  split=v['split'],name=v['name'],old=old,new=new,passed=not new['issues'])
if __name__=='__main__':
    out=U/sys.argv[1];out.mkdir()
    items=[]
    for k in motions():
        path=U/'run1'/f'{k}_9.npy'
        if k=='M0892':path=U/'run2'/f'{k}_14.npy'
        if k=='M0655':path=U/sys.argv[2]
        items.append((out,k,path))
    with ProcessPoolExecutor(4) as pool:
        results=dict(pool.map(test,items))
    assert len(results)==22
    save(out/'quality.json',results)
    for k,v in results.items():
        if not v['passed']:print(k,v['new'])
    for side in ('old','new'):
        r=[v[side] for v in results.values()]
        print(side,sum(not v['issues'] for v in r),sum(len(v['failed']) for v in r),sum(v['air'] for v in r),sum(v['samples'] for v in r))
        print({k:round(max(v[k] for v in r),5) for k in ('peak_change','ballistic','slip','root_rms','force','torque','duty','collision','speed')})
    assert all(v['passed'] for v in results.values())
