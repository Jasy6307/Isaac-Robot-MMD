"""Build a training-only 1,000-motion feature bank with C1 per-motion reset priors."""
from bank44 import ROOT,HERE,read,save,digest,features
import numpy as np
import c1
U=ROOT/'U466'
L=ROOT/'U46/library'
SEAL='4186978b09336bc828d7d92e78c5de373b305f52d0ecaa9a28c9381505ceebbb'
def verify():
    assert digest(L/'seal.json')==SEAL
    m=read(L/'seal.json')
    assert m['model']==c1.protocol()['model']
    for f,h in m['files'].items():
        if f.startswith('train/') or f=='split.json':assert digest(L/f)==h
    meta=read(L/'train/meta.json')
    ids=read(L/'split.json')
    assert [k.split('_')[1] for k in meta]==ids['C1']+ids['train']
    assert len(meta)==1000 and len(ids['C1'])==327
    assert len(set(ids['C1']+ids['train']+ids['validation']+ids['blind']))==1200
    return meta
def prepare():
    meta=verify()
    U.mkdir()
    history={}
    for folder,keys in [(ROOT/'U453/prior',list(meta)[:327]),(ROOT/'U46/zero',list(meta)[327:])]:
        s=read(folder/'summary.json')
        assert s['model']==c1.protocol()['model'] and digest(folder/'summary.json')==read(folder/'audit.json')['summary']
        for k in keys:
            key=k if len(keys)==327 else 'train_'+k.split('_')[1]
            r=s['items'][key]
            assert r['ref_hash']==meta[k]['hash'] and len(r['outcomes'])==16
            history[k]={j:r[j] for j in ('pass_rate','steps','completed','planned','ref_hash','outcomes','durations')}
    assert [sum(history[k]['pass_rate']>=.5 for k in part) for part in (list(meta)[:327],list(meta)[327:])]==[323,417]
    with np.load(L/'train/references.npz') as z:
        x=z['x'];lengths=z['lengths']
    data=np.concatenate([features(v) for v in np.split(x,lengths.cumsum()[:-1])])
    assert data.shape==(184769,373) and np.isfinite(data).all() and data.dtype==np.float32
    np.save(U/'features.npy',data)
    save(U/'lengths.json',lengths.tolist())
    save(U/'history.json',history)
    save(U/'bank.json',dict(bank=SEAL,model=c1.protocol()['model'],files={f:digest(U/f) for f in ['features.npy','lengths.json','history.json']}))
    print(data.shape,data.nbytes/2**20)
def inputs():
    meta=verify()
    s=read(U/'bank.json')
    assert s['bank']==SEAL and s['model']==c1.protocol()['model']
    for f,h in s['files'].items():assert digest(U/f)==h
    return meta,np.load(U/'features.npy'),read(U/'lengths.json'),read(U/'history.json')
if __name__=='__main__':prepare()
