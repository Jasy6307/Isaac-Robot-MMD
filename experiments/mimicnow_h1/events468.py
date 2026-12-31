"""Offline diagnostics on fixed reference events, including failures before landing."""
from phase468 import U,read,np,phases
from bank44 import features,save
from movie444 import archives
def main():
    a,b=[archives(U/k/'eval') for k in ('baseline','selected')]
    assert a[1]==b[1]
    result={}
    for split in ('train','held'):
        air_count=contacts=landings=0
        survive=np.zeros(2,int);air_ok=survive.copy();one_ok=survive.copy()
        speeds=[[],[]];case=[]
        for key,v in a[1].items():
            if (split=='train')!=(v['group'] in ('old','added')):continue
            jump='跳跃与落地' in v['name']
            if not jump and '单脚支撑' not in v['name']:continue
            with np.load(v['path']) as src:x=src['x']
            z=features(x)[:,350:372:3].reshape(-1,2,4).min(2)
            air=phases(z)[:,1]
            one=np.flatnonzero(((z<.025).sum(1)==1)&(z.max(1)>.05)) if not jump else np.array([],int)
            one=one[(one>0)&(one<len(x)-60)]
            flight=np.flatnonzero(air[1:])+1 if jump else np.array([],int)
            ends=np.flatnonzero(air[:-1]&~air[1:])+1 if jump else []
            contacts+=len(one);air_count+=len(flight)
            durs=np.array([p[2]['items'][key]['durations'] for p in (a,b)])
            for m,p in enumerate((a,b)):
                with np.load(p[0]/(key+'.npz')) as zfile:
                    f=zfile['force'];roots=zfile['roots']
                valid=one[one<=len(f)]
                one_ok[m]+=int(((f[valid-1]>30)==(z[valid]<.025)).all(1).sum())
                valid=flight[flight<=len(f)]
                air_ok[m]+=int((f[valid-1]<15).all(1).sum())
                for i in ends:
                    end=i+11
                    if end>=len(x):continue
                    if not m:landings+=16
                    survive[m]+=(durs[m]>=end).sum()
                    shared=np.where((durs>=end).all(0))[0]
                    dv=roots[end-1,shared,7:9]-x[end,12:14]
                    speeds[m].extend(np.linalg.norm(dv,axis=1).tolist())
        result[split]=dict(single_frames=contacts,single_match=one_ok.tolist(),air_frames=air_count,unloaded=air_ok.tolist(),
            landing_positions=landings,reached=survive.tolist(),shared=len(speeds[0]),speed_mae=[float(np.mean(v)) if v else None for v in speeds])
        print(split,result[split])
    save(U/'events_audit.json',result)
if __name__=='__main__':main()
