"""Select by training groups only, before opening either held-out group."""
import argparse
from bank44 import *

def score(arm,job):
    path=RUN/job/arm
    data=read(path/'result.json')
    assert data['step']==data['rounds']==36 and data['seed']==4401 and data['n']==8192
    assert sum(data['samples'].values())==8192*36*24
    for k,v in read(path/'check0036.json').items():assert v['group'] in ('old','new')
    q=data['checks']['36']
    valid=not q['lost'] and q['forgot']<=.01
    # One point of old regression costs at least two points of new accuracy.
    value=q['new']+.20*q['new_steps']+q['old']-2*q['forgot']
    file=path/'policy0036.pt'
    assert digest(file)==read(path/'latest.json')['sha256']
    return dict(arm=arm,job=job,eligible=valid,score=value,sps=data['sps'],seconds=data['seconds'],
                params=data['params'],actor_params=data['actor_params'],file=str(file),weights=digest(file),**q)

def choose(items,tolerance):
    pool=[i for i in items if i['eligible']]
    if not pool:
        pool=sorted(items,key=lambda i:(len(i['lost']),i['forgot'],-i['score']))[:1]
    top=max(i['score'] for i in pool)
    return max((i for i in pool if i['score']>=top-tolerance),key=lambda i:i['sps'])

def main(step):
    if step=='forget':
        items=[score(k+'S','forget2') for k in 'ABCD']
        # A is a negative control, not a retention mechanism.
        best=choose(items[1:],.002)
        tip='防遗忘方法'
    else:
        old=read(RUN/'forget_choice.json')['best']
        m=old['arm'][0]
        items=[score(m+'S','forget2'),score(m+'M','size'),score(m+'L','size')]
        best=choose(items,.015)
        tip='网络与方法'
    obj=dict(best=best,items=items,script=digest(Path(__file__)))
    save(RUN/(step+'_choice.json'),obj)
    for a in items:print(a['arm'],a['eligible'],a['score'],a['sps'],a['old'],a['new'],a['forgot'],a['lost'])
    event('select',best['arm'],f"{tip}暂选 {best['arm']}，等样本第 36 轮，后续独立检查。")
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('forget','size'))
    main(p.parse_args().mode)
