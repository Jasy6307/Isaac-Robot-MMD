"""Checkpoint choice based exclusively on the 1000 training motions."""
from bank466 import U as BANK, read, save, digest, np
from compare466 import score
import sys,json
U=BANK.parent/'U467'
def assess():
    prior=read(BANK/'history.json')
    keys=list(prior)
    rows=[]
    for f in U.glob('*/progress.json'):
        d=f.parent
        r=read(f)
        assert r['script']==digest(__import__('pathlib').Path(__file__).with_name('train467.py'))
        for i,check in r['checks'].items():
            it=int(i)
            raw=read(d/f'check{it:04}.json')
            assert list(raw)==keys and all(v['reps']==24 for v in raw.values())
            old=score(raw,prior,keys[:327]);new=score(raw,prior,keys[327:])
            assert old==read(d/f'metrics{it:04}.json')['old']
            ck=d/f'policy{it:04}.pt'
            assert digest(ck)==check['sha256']
            row=dict(step=it,run=d.name,model=check['sha256'],old=old['passed'],keep=old['retained'],
                     lost=old['lost'],forget=old['forgetting_pp'],added=new['passed'],rate=new['replica'],
                     total=old['passed']+new['passed'],eligible=old['retained']>=320 and old['forgetting_pp']<=1 and new['passed']>=417,
                     value=new['passed']-2*len(old['lost']))
            rows.append(row)
    rows.sort(key=lambda v:v['step'])
    assert [r['step'] for r in rows]==list(range(120,rows[-1]['step']+1,120))
    for z in rows:print(z)
    valid=[v for v in rows if v['eligible']]
    best=max(valid,key=lambda v:(v['value'],v['keep'],v['rate'])) if valid else None
    last=rows[-1]
    target=480
    if last['step']>=480:
        target=last['step']
        if last['eligible'] and last['value']>=max(v['value'] for v in rows[-3:]) and (last['value']-rows[-3]['value']>=8 or last['rate']-rows[-3]['rate']>=.012):
            target+=240
    print('target',target,'best',best and best['step'])
    if '--lock' in sys.argv:
        assert best and target==last['step'] and not (U/'choice.json').exists()
        save(U/'choice.json',dict(selected=best,history=rows))
if __name__=='__main__':assess()
