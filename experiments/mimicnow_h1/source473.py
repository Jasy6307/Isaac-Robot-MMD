"""Prospective, source-file-disjoint airborne window discovery. No policy inputs."""
from pool46 import *
from scipy.ndimage import gaussian_filter1d
D=ROOT/'U473'
def forbidden():
    return {v['original']['sha256'] for v in read(W/'library/manifest.json').values()}|{v['row']['SHA256'] for v in prior().values()}
def events(p,h):
    floor=h.min(1)
    pelvis=gaussian_filter1d(p[:,0,2].astype(float),1.1)
    a=np.gradient(np.gradient(pelvis))*900
    airborne=floor>.023
    starts,ends=np.where(np.diff(np.r_[0,airborne,0])==1)[0],np.where(np.diff(np.r_[0,airborne,0])==-1)[0]
    out=[]
    for i,j in zip(starts,ends):
        if not (3<=j-i<=24 and i>=10 and j+10<len(p)):continue
        mid=int(i+np.argmax(floor[i:j]))
        height=float(floor[mid])
        if height<.038 or height>.65:continue
        lift=float(pelvis[i:j].max()-.5*(pelvis[i-9:i].min()+pelvis[j:j+9].min()))
        az=float(np.mean(a[i:j]))
        if lift<.024 or az> -1.65:continue
        if max(floor[i-8:i].min(),floor[j:j+8].min())>.015:continue
        out.append((mid,int(i),int(j),round(height,4),round(lift,4),round(az,3)))
    return out
def build():
    D.mkdir(exist_ok=True)
    used=forbidden()
    found=[];stats=Counter();skips={}
    for r in p.rows(LIB/'unique.csv'):
        if r['项目用途']!='新增' or r['可转换']!='True' or r['SHA256'] in used:continue
        stats['unused']+=1
        if r['分类提示'] in ('双人互动','舞蹈') or re.search('climb|ladder|stair|chair|floor|sitting|lie down|crawl|cartwheel|subjects|playground|vault|handstand|somersault|flip|trampoline|uneven|terrain|swing on|from.*box|off.*platform',r['描述'],re.I) or any(a in r['源信号提示'] for a in ('归零','异常')):continue
        with np.load(LIB/r['归一化相对路径']) as f:x,h=f['p'],f['heights']
        if len(x)<45:continue
        stats['scanned']+=1
        ev=events(x,h)
        if not ev:continue
        options=[]
        for mid,i,j,peak,lift,az in ev:
            n=min(74,len(x)-1)
            start=max(0,min(mid-n//2,len(x)-1-n))
            def cost(t):
                return float(np.linalg.norm(x[t+1,0,:2]-x[t-1,0,:2])*15)+10*float(h[t].min())
            if start+n<len(x)-1:
                end=min(range(max(j+10,start+n-10),min(start+n+12,len(x)-1)),key=cost,default=start+n)
                n=end-start
            if not(45<=n<=90 and start<=i-9 and j<=start+n-9):continue
            if max(h[start].min(),h[start+n].min())>.016:continue
            if np.linalg.norm(np.diff(x[start:start+n+1,0],axis=0),axis=1).max()>.24:continue
            quality=min(peak,.25)-.001*abs(az+9.81)-.003*sum(start<=w[0]<=start+n for w in ev)
            options.append((quality,start,n,mid,i,j,peak,lift,az))
        if not options:continue
        _,start,n,mid,i,j,peak,lift,az=max(options)
        assert digest(LIB/r['BVH相对路径'])==r['SHA256']
        d=source(r,int(start),int(n))
        d.update(event=[i-start,j-start],peak=peak,lift=lift,az=az,explicit=bool(re.search(r'jump|hop|leap|skip|bound',r['描述'],re.I)))
        found.append(d)
    found.sort(key=lambda v:(not v['explicit'],-v['peak'],v['row']['编号']))
    data={f'J{i:03d}':v for i,v in enumerate(found,1)}
    save(D/'pool.json',data);save(D/'screen.json',dict(stats))
    print(stats,Counter((v['row']['动作库'],v['explicit'],v['peak']>.1) for v in found))
if __name__=='__main__':build()
