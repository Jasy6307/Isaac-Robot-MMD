"""Prospective sources and window generation. Never access rollout results."""
import prep443 as p
from prep443 import LIB,HERE,ROOT,read,save,digest,Path,np
import re,sys,random
from collections import Counter
W=ROOT/'U46'
def prior():
    return {k:v for f in ['U443/sources','U450/fresh/sources','U450/fresh/extra','U452/novel/sources'] for k,v in read(ROOT/(f+'.json')).items()}
def source(r,i,n):
    path=LIB/r['归一化相对路径']
    h=digest(path)
    suffix='_60hz' if 'normalized_60hz/' in r['归一化相对路径'] else ''
    c=read(LIB/('source'+suffix)/r['动作库']/(r['编号']+'.json'))
    assert c['norm_sha256']==h and c['fps']==int(r['源帧频'])
    with np.load(path) as z:
        ix=z['source_indices']
        return dict(row=r,start=i,steps=n,input_hash=h,first=int(ix[i]),last=int(ix[i+n]),family=r['动作库']+'_'+r['编号'].rsplit('_',1)[0])
def build():
    W.mkdir()
    used={v['row']['SHA256'] for v in prior().values()}
    candidates=[r for r in p.rows(LIB/'unique.csv') if r['项目用途']=='新增' and r['可转换']=='True' and float(r['选段秒数'] or 0)>=3 and r['SHA256'] not in used]
    assert len(used)==575 and len(candidates)==2015
    out={};skip={}
    for r in candidates:
        topic=r['分类提示']
        if topic in ('舞蹈','双人互动','未标注') or re.search(r'danc|salsa|ballet|ladder|stair|climb|chair|stool|terrain|sit down|sitting|sit on|lie down|crawl|cartwheel|2 subjects|playground|on the ground|on floor|vault|handstand|somersault|backflip|tango|breakdance',r['描述'],re.I):
            skip[r['编号']]=topic
            continue
        assert digest(LIB/r['BVH相对路径'])==r['SHA256']
        d=source(r,int(r['选段起点30Hz']),round(float(r['选段秒数'])*30))
        out['M%04d'%(len(out)+1)]=d
    save(W/'skipped.json',skip)
    save(W/'pool.json',out)
    print(len(out),Counter(d['row']['分类提示'] for d in out.values()),flush=True)
def job(j):
    import retarget443 as rt,release443 as rel,subframe443 as sub
    p.U=rt.U=rel.U=W
    sub.OUT=W/'sub'
    k,d=j
    out=W/'qa'/(k+'.json')
    if out.exists():return k,read(out)['status']
    p.seed(j)
    attempts={}
    for mode in [3,6,7]:
        run='r'+str(mode)
        rt.run((k,d,mode,run))
        m=rel.inspect(k,d,run)
        q=m['qa']
        issues=list(q['warnings'])
        if q['step_speed_ratio']>1.00001:issues.append('步间超速')
        if q['tail_id']!=None and q['tail_id']<.8:issues.append('尾段动力学')
        if not np.isfinite(q['native_slip_mps']):issues.append('无支撑')
        if not issues:
            _,a=sub.job((k+'_'+run,m))
            if a['above_1mm']:issues.append('子帧碰撞')
        attempts[run]=issues
        if not issues:break
        if mode==3 and (q['wrist_rms_cm']>10 or q['root_shift_cm']>14 or q['native_id']<.55):break
    status='reject' if issues else 'ok'
    save(out,dict(status=status,attempts=attempts,clip=m))
    return k,status,run,issues
def work(pool,n):
    for s in ['seed','r3','r6','r7','qa','sub']:(W/s).mkdir(exist_ok=True)
    tasks=[(k,d) for k,d in pool.items() if not (W/'qa'/(k+'.json')).exists()]
    random.Random(460).shuffle(tasks)
    def risk(j):
        r=j[1]['row']
        return (r['分类提示'] in ('低位或环境交互',) or float(r['根调整cm'] or 99)>12 or float(r['腕误差cm'] or 99)>10 or float(r['逆动力学可行率'] or 0)<.4)
    tasks.sort(key=risk)
    p.batch(job,tasks,n)
if __name__=='__main__':
    if not (W/'pool.json').exists():build()
    work(read(W/(sys.argv[1]+'.json')),int(sys.argv[2]))
