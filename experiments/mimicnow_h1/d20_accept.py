"""Audit a completed benchmark suite and publish the selected default."""
import argparse
import json
import math
import re
import time
from pathlib import Path
import torch
from src.d20_monitor import dashboard,write

BASE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def verify(path):
    r=read(path/'result.json')
    n=r['envs']
    checks=r['checks']
    events=[json.loads(v) for v in (path/'events.jsonl').read_text(encoding='utf8').splitlines()]
    cycles=[x for x in events if x['event']=='cycle']
    samples=read(path/'gpu.json')
    conditions=[
        r['passed'],r['resets']>0,len(cycles)==r['cycles'],len(samples)>10,
        r['replay_size']==r['blocks']*n*r['steps'],checks['sensors']==2*n,
        .8<checks['min_load']<=checks['max_load']<1.2,
        checks['airborne_force']<=1,checks['other_state_delta']<=1e-5,
        all(math.isfinite(x[k]) for x in cycles for k in ('rate','ml','al','vl','mg','ag')),
        all(math.isclose(x['rate']*x['seconds'],n*r['steps']) for x in cycles),
        events[-1]['event']=='summary']
    log=path.with_suffix('.log')
    if log.exists():
        raw=log.read_bytes()
        data=raw.decode('utf16' if raw.startswith(b'\xff\xfe') else 'utf8',errors='replace')
        conditions.append(not re.search(r'\[error\]|overflow|out of memory|traceback|illegal memory',data,re.I))
    if not all(conditions):
        raise RuntimeError(f'{path} failed checks {conditions}')
    return dict(run=path.name,rate=r['rate'],min_free_pct=100*min(x[1] for x in samples)/r['total_mib'],
                startup_s=events[1]['ts']-events[0]['ts'],samples=len(samples))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--suite',default='d20_perf')
    p.add_argument('--choose',required=True)
    p.add_argument('--audit',required=True)
    args=p.parse_args()
    if not all(x.isidentifier() for x in vars(args).values()):
        p.error('Expected identifiers')
    folder=BASE.parents[1]/'output/mimicnow_h1'/args.suite
    results={f.parent.name:verify(f.parent) for f in folder.glob('*/result.json')}
    audit=read(folder/args.audit/'audit.json')
    selected=folder/args.choose
    r=read(selected/'result.json')
    summary=results[args.choose]
    cfg=read(BASE/'configs/d20.json')
    eligible=[]
    for name,metrics in results.items():
        x=read(folder/name/'result.json')
        if (x['checks'].get('reset_error',1)<=3e-5 and x['cycles']>=x['blocks']+2
                and 10<=metrics['min_free_pct']<14 and x['save']
                and x['clips']==r['clips'] and x['steps']==r['steps']):
            eligible.append(metrics)
    if not eligible or max(eligible,key=lambda m:m['rate'])['run']!=args.choose:
        raise RuntimeError('Selected run is not the fastest eligible configuration')
    if (not all(r[k]==v for k,v in cfg.items()) or r['cycles']<r['blocks']+2
            or r['checks'].get('reset_error',1)>3e-5
            or summary['min_free_pct']<10 or not 10<=r['free_pct']<14):
        raise RuntimeError('Default settings or reserve mismatch')
    if (args.audit not in results or len(audit['clips'])!=22 or not all(.8<x<1.2 for x in audit['overlap_load'])
            or sum(x['count'] for x in audit['clips'].values())!=audit['episodes']):
        raise RuntimeError('Incomplete audit')
    # Frozen F1, single-environment reference in 09-stage-d.md.
    for i,frame in enumerate((83,86,87,92,89,93,87,86),1):
        clip=audit['clips'][f'M{i}']
        if clip['falls']!=clip['count'] or not frame==clip['min_steps']==clip['max_steps']:
            raise RuntimeError(f'Unexpected F1 failure frame M{i}')
    for name,c in audit['clips'].items():
        if name.startswith(('L','T')) and (c['falls'] or c['min_steps']!=c['steps']):
            raise RuntimeError(f'Unexpected F1 early stop {name}')
    cp=torch.load(selected/'training.pt',map_location='cpu',weights_only=True)
    for k in ('actor','world','value'):
        if not all(torch.isfinite(v).all() for v in cp[k].values()):
            raise ValueError(k)
    if len(cp['optimizers'])!=3 or not cp['actor']['feedback.4.weight'].any():
        raise RuntimeError('Missing training updates')
    for opt,batches in zip(cp['optimizers'],(r['wm_steps'],r['actor_steps'],r['actor_steps'])):
        expected=1+r['cycles']*batches
        if not opt['state'] or any(int(v['step'])!=expected for v in opt['state'].values()):
            raise RuntimeError('Optimizer update count mismatch')
    original=torch.load(folder.parent/'fusion_v1/F1.pt',map_location='cpu',weights_only=True)
    if any(not torch.equal(v,cp['actor']['base.'+k]) for k,v in original['actor'].items()):
        raise RuntimeError('Changed frozen actor')
    record=dict(ts=time.time(),clock=time.strftime('%H:%M:%S'),event='finished',run='selection',
                chosen=args.choose,free_pct=r['free_pct'],note=f"默认 {r['envs']:,} 环境 · 模型 {r['wm']} · 策略 {r['actor']} · 回放 {r['blocks']} 块")
    out=folder/'selection'
    out.mkdir(exist_ok=False)
    write(out/'checks.json',json.dumps(dict(runs=results,selected=args.choose,audit=args.audit),indent=2))
    write(out/'events.jsonl',json.dumps(record,ensure_ascii=False)+'\n')
    dashboard(folder)
    print(record)


if __name__=='__main__':
    main()
