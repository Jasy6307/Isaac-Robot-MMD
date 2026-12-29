"""Read the locked U4.4.3 archive with an explicit 327-ID training allowlist.
Running this module packs and tests features only, never creates a PPO run.
"""
from bank44 import Bank,ROOT,read,save,digest,features,create,np
U=ROOT/'U443'
L=U/'library'
def training():
    seal=read(L/'seal.json')
    assert seal['schema']=='u443.1'
    for file,h in seal['inputs'].items():
        if digest(U/file)!=h:raise ValueError(file)
    manifest=read(L/'manifest.json');split=read(L/'split.json')
    ids=read(L/'training_ids.json')
    assert ids==split['retained']+split['train'] and len(set(ids))==len(ids)==327
    assert len(set(manifest))==409 and sorted(sum(split.values(),[]))==sorted(manifest)
    assert len({v['original']['sha256'] for v in manifest.values()})==len(manifest)
    for k in ids:
        m=manifest[k];path=L/(k+'.npz')
        if m['group'] not in ('retained','train') or m['qa']['warnings'] or digest(path)!=m['ref_hash']:
            raise ValueError('Unsafe training input '+k)
        with np.load(path,allow_pickle=False) as a:x=a['x']
        assert len(x)==m['native_steps']+m['qa']['tail_steps']+61
        yield k,m,x

if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    data=list(training())
    target=U/'training_bank'
    rows=[features(x) for k,m,x in data]
    assert all(np.isfinite(r).all() for r in rows)
    create(target,rows)
    packed=Bank.load(target,'cpu')
    idx=torch.arange(len(data))
    for t in (torch.zeros_like(idx),torch.tensor([m['native_steps'] for k,m,x in data]),packed.lengths):
        assert np.array_equal(packed(idx,t).numpy(),np.stack([r[int(j)] for r,j in zip(rows,t)]))
    selected=dict(ids=[k for k,m,x in data],native_steps=[m['native_steps'] for k,m,x in data],
                  training_frames=len(packed.data),shape=list(packed.data.shape),seal=digest(L/'seal.json'),
                  data=digest(target/'packed.npy'),index=digest(target/'meta.json'))
    save(target/'training.json',selected)
    print('Verified 327 train, 82 excluded',selected['shape'],sum(selected['native_steps']))
