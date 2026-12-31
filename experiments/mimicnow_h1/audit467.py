"""Check all official intervals for sampling coverage, teacher identity and checkpoint linkage."""
from budget467 import U,BANK,read,save,digest,np,json
from defaults466 import defaults
from pathlib import Path
def run():
    cfg=defaults()
    choice=read(U/'choice.json')
    out=[]
    timing=[]
    start=0
    for folder in dict.fromkeys(r['run'] for r in choice['history']):
        d=U/folder
        r=read(d/'result.json')
        assert r['script']==digest(Path(__file__).with_name('train467.py'))
        assert r['bank']==digest(BANK/'bank.json') and r['parent']==cfg['parent']
        assert r['mode']=='teacher' and r['envs']==cfg['envs'] and r['seed']==450
        assert len(r['timings'])==r['rounds']-start
        timing.extend(r['timings'])
        samples=np.zeros(1000,dtype=np.int64)
        intervals={}
        for i,(coverage,log) in enumerate(zip((d/'coverage.jsonl').read_text().splitlines(),(d/'steps.jsonl').read_text().splitlines(),strict=True),1):
            row=json.loads(coverage);s=json.loads(log)
            assert row['step']==s['step']==start+i and np.isfinite(s['kl'])
            v=np.array(row['slots'])
            assert v.shape==(1000,3) and v.min()>=0 and v.sum()==cfg['samples'] and v[:327].sum()==s['old']
            samples+=v.sum(1)
            if i%120==0:
                assert samples.min()>0
                key=start+i
                weights=list(read(d/f'resets{key-119:04}.json').values())
                assert np.isclose(sum(weights[:327]),.3) and np.isclose(sum(weights),1.)
                assert digest(d/f'policy{key:04}.pt')==r['checks'][str(key)]['sha256']==choice['history'][key//120-1]['model']
                intervals[key]=int(samples.min())
                samples.fill(0)
        assert start+i==r['rounds'] and not samples.any()
        start+=i
        out.append(dict(name=folder,rounds=i,seconds=sum(r['timings']),min_free=r['min_free_mib'],min_samples=intervals))
    assert len(timing)==choice['history'][-1]['step']
    report=dict(runs=out,samples=len(timing)*cfg['samples'],seconds=sum(timing),sps=round(len(timing)*cfg['samples']/sum(timing)),choice=digest(U/'choice.json'))
    save(U/'training_audit.json',report)
    print(report)
if __name__=='__main__':run()
