"""State error 12 control steps before early stops in the held single-leg partition."""
from diagnose469 import U,BASE,read,save,np,com,features
def main():
    p=read(BASE/'selected/eval/plan.json')
    d=read(U/'summary.json')['single']
    data={}
    for v in d:
        if v['split']!='held':continue
        k=v['id']
        with np.load(p[k]['path']) as src:x=src['x']
        with np.load(BASE/'selected/eval'/(k+'.npz')) as f:
            actual=f['x'];n=len(actual)
        c=com(actual);r=com(x[:n])
        # Use finite differences on each measured trajectory, avoid crossing the termination frame.
        def capture(a):
            return a[:,:2]+np.gradient(a[:,:2],axis=0)*30*np.sqrt(a[:,2:3].clip(.1)/9.81)
        error=np.linalg.norm(capture(c)-capture(r),axis=1)
        h=features(x)[:n,350:372:3].reshape(n,2,4).min(2)
        one=(h<.025).sum(1)==1
        data[k]=dict(n=n-1,term=v['term'],passed=v['passed'],peak=float(error.max()),timings={})
        for offset in (12,6,1):
            if n<=offset+1:continue
            i=n-offset-1
            data[k]['timings'][offset]=dict(error=float(error[i]),pos=float(np.linalg.norm(c[i,:2]-r[i,:2])),height=float(c[i,2]-r[i,2]),single=bool(one[i]))
        data[k]['error']=error.tolist()
    out={}
    for offset in (12,6,1):
        pairs=[]
        for k,v in data.items():
            if not v['term'] or offset not in v['timings']:continue
            i=v['n']-offset
            matches=[e['error'][i] for e in data.values() if e['passed'] and i<e['n']-1]
            if matches:pairs.append([v['timings'][offset]['error'],np.median(matches),v['timings'][offset]['pos'],v['timings'][offset]['height']])
        out[offset]=dict(count=len(pairs),medians=np.median(pairs,axis=0).tolist())
    print(out)
    save(U/'balance.json',dict(summary=out,items=data))
if __name__=='__main__':main()
