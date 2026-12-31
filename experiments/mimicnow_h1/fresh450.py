"""Prospective source holdout, sealed without reading any policy or rollout."""
import prep443 as prep
from prep443 import ROOT,LIB,read,save,digest,np,batch,rows
from pathlib import Path
U=ROOT/'U450/fresh'
families={
'行走后退':'SlideFeet_BW WalkingStickRight_BW DragLeftLeg_FW InTheDark_BW Swimming_BW WalkingStickLeft_FW LeanLeft_FW DragRightLeg_BW DragRightLeg_FW',
'侧移转向':'69_49 LegsApart_SW DragLeftLeg_SW InTheDark_SW WalkingStickRight_SW WalkingStickLeft_SW 69_64 91_24 111_30',
'单脚跳跃':'83_51 13_11 83_40 16_02 83_49 83_53 13_31 83_48 83_45 16_01 83_52 13_30',
'上身换重':'115_01 124_12 62_17 54_04 64_27 56_02 55_10 70_03 142_07 62_07 54_16 115_06',
}
def make():
    prior=read(ROOT/'U443/sources.json')
    used={v['row']['SHA256'] for v in prior.values()}
    family={(v['row']['动作库'],v['row']['编号'].rsplit('_',1)[0]) for v in prior.values()}
    pool={r['编号']:r for r in rows(LIB/'unique.csv') if r['项目用途']=='新增' and r['爱音初筛']=='通过' and r['SHA256'] not in used}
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
            src[f'Z{len(src)+1:03}']=dict(row=r,group='fresh',category=g,start=i,steps=n,input_hash=sha,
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

if __name__=='__main__':
    U.mkdir(exist_ok=True)
    for name in ['seed','r3','r6','r7','accepted']:(U/name).mkdir(exist_ok=True)
    src=make()
    if (U/'sources.json').exists():assert src==read(U/'sources.json')
    else:save(U/'sources.json',src)
    batch(job,list(src.items()),4)
    plan={};meta={}
    for cat in families:
        for k,d in src.items():
            f=U/'accepted'/(k+'.json')
            if d['category']!=cat or not f.exists():continue
            m=read(f)
            assert not m['qa']['warnings'] and digest(Path(m['path']))==m['ref_hash']
            plan['fresh_'+k]=dict(path=m['path'],ref_hash=m['ref_hash'],group='fresh',name=d['name'])
            meta[k]=dict(**d,qa=m['qa'],native_steps=d['steps'])
            if sum(v['category']==cat for v in meta.values())>=6:break
    assert len(meta)==24,len(meta)
    save(U/'manifest.json',meta)
    save(U/'plan.json',plan)
    save(U/'seal.json',{name:digest(U/name) for name in ['manifest.json','sources.json','plan.json']})
    print('sealed',list(meta))
