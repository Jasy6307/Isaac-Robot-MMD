"""Prospective source holdout, sealed without reading any policy or rollout."""
import prep443 as prep
from prep443 import ROOT,LIB,read,save,digest,np,batch,rows
from pathlib import Path
U=ROOT/'U452/novel'
families={
'前行摆臂':'BeatChest_FW OnPhoneRight_FW WalkingStickRight_FW Superman_FW OnToesBentForward_FW Star_FW Swat_FW LegsApart_FW',
'后退换重':'SpinAntiClock_BW OnToesBentForward_BW Swat_BW DragLeftLeg_BW HandsInPockets_BW LimpLeft_BW Teapot_BW GracefulArms_BW',
'侧移转向':'Chicken_SW SpinClock_SW Swimming_SW Sweep_SW CrossOver_SW FairySteps_SW SlideFeet_SW ShieldedRight_SW',
'高速移动':'PigeonToed_FR WalkingStickLeft_FR FairySteps_SR LimpLeft_FR Robot_FR DragLeftLeg_SR TogetherStep_FR Sweep_SR Swat_FR Dinosaur_FR KarateChop_FR LegsApart_FR',
'上身与屈伸':'124_04 115_07 79_01 24_01 56_08 70_04 27_02 83_22',
'全身组合':'86_14 86_03 91_52 83_41 118_06 83_56 91_49 118_14 79_30 28_01 80_02 32_07',
}
def make():
    prior=read(ROOT/'U443/sources.json')
    for f in ('sources','extra'):
        prior.update(read(ROOT/'U450/fresh'/(f+'.json')))
    used={v['row']['SHA256'] for v in prior.values()}
    family={(v['row']['动作库'],v['row']['编号'].rsplit('_',1)[0]) for v in prior.values()}
    pool={r['编号']:r for r in rows(LIB/'unique.csv') if r['项目用途']=='新增' and r['可转换']=='True' and float(r['选段秒数'] or 0)>=3 and r['SHA256'] not in used}
    src={}
    for g,names in families.items():
        for name in names.split():
            r=pool[name]
            assert digest(LIB/r['BVH相对路径'])==r['SHA256']
            p=LIB/r['归一化相对路径']
            sha=digest(p)
            suffix='_60hz' if 'normalized_60hz/' in str(r['归一化相对路径']) else ''
            cache=read(LIB/('source'+suffix)/r['动作库']/(name+'.json'))
            assert cache['norm_sha256']==sha and cache['fps']==int(r['源帧频'])
            i=int(r['选段起点30Hz']);n=round(30*float(r['选段秒数']))
            with np.load(p) as a:
                ix=a['source_indices']
                first,last=int(ix[i]),int(ix[i+n])
            src[f'Y{len(src)+1:03}']=dict(row=r,group='novel',category=g,start=i,steps=n,input_hash=sha,
                name=g+' '+name,first=first,last=last,new_family=(r['动作库'],name.rsplit('_',1)[0]) not in family)
    assert len(src)==len({v['row']['SHA256'] for v in src.values()})
    return src

def job(j):
    import retarget443 as rt,release443 as rel
    prep.U=rt.U=rel.U=U
    k,d=j
    prep.seed(j)
    for mode in [3,6,7]:
        folder='r'+str(mode)
        rt.run((k,d,mode,folder))
        m=rel.inspect(k,d,folder)
        if not m['qa']['warnings']:
            save(U/'accepted'/(k+'.json'),m)
            return k,mode,'ok'
    return k,'excluded',m['qa']['warnings']

def audit(src):
    import duplicate443 as a
    prior=read(ROOT/'U443/sources.json')
    for f in ('sources','extra'):prior.update(read(ROOT/'U450/fresh'/(f+'.json')))
    all_src={**prior,**src};keys=list(all_src)
    assert len(all_src)==len(prior)+len(src)
    scores,m=a.match(tuple(np.stack(col) for col in zip(*(a.features(a.read(k,d)) for k,d in all_src.items()))))
    strict=a.limits(m,a.STRICT)
    review=a.limits(m,a.REVIEW)
    warnings={}
    for i in range(len(prior),len(keys)):
        warnings[keys[i]]={name:[keys[j] for j in np.where(mask[i,:i])[0]] for name,mask in [('strict',strict),('review',review)]}
    return dict(prior_count=len(prior),threshold=a.REVIEW,pairs=warnings)

if __name__=='__main__':
    import sys
    U.mkdir(exist_ok=True)
    for name in ['seed','r3','r6','r7','accepted']:(U/name).mkdir(exist_ok=True)
    src=make()
    if (U/'sources.json').exists():assert src==read(U/'sources.json')
    else:save(U/'sources.json',src)
    if '--seal' not in sys.argv:
        result=audit(src)
        save(U/'duplicates.json',result)
        todo=[(k,v) for k,v in src.items() if not result['pairs'][k]['review']]
        batch(job,todo,3)
        raise SystemExit(0)
    assert not (U/'seal.json').exists()
    result=read(U/'duplicates.json')
    plan={};meta={}
    for cat in families:
        for k,d in src.items():
            f=U/'accepted'/(k+'.json')
            if d['category']!=cat or not f.exists() or result['pairs'][k]['review']:continue
            m=read(f)
            assert not m['qa']['warnings'] and digest(Path(m['path']))==m['ref_hash']
            plan['novel_'+k]=dict(path=m['path'],ref_hash=m['ref_hash'],group='novel',name=d['name'])
            meta[k]=dict(**d,qa=m['qa'],native_steps=d['steps'])
            if sum(v['category']==cat for v in meta.values())>=4:break
    assert len(meta)==24,len(meta)
    save(U/'manifest.json',meta)
    save(U/'plan.json',plan)
    save(U/'seal.json',{name:digest(U/name) for name in ['manifest.json','sources.json','plan.json','duplicates.json']})
    print('sealed',list(meta))
