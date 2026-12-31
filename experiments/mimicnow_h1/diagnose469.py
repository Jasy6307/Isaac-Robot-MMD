"""Offline, read-only analysis of the U468 evaluation and reference library."""
from probe469 import BASE,U,group,read,save,digest,plan,protocol,np,Path
from movie444 import archives
from bank44 import features
from src.robot import load
from src.kinematics import Kinematics
from src.u41 import IDX
import torch,csv,json
from collections import Counter
torch.set_num_threads(2)
r=load()
fk=Kinematics(r)
bodies=[r['bodies'][k] for k in fk.names]
mass=np.array([b['mass'] for b in bodies])
assert len(mass)==35 and np.isclose(mass.sum(),r['mass'])
centres=np.array([b['com'] for b in bodies])
leg=np.array(IDX[3:])
joints=r['joints']
kp,kd,cap,speed=[np.array([j[s] for j in joints]) for s in ('kp','kd','effort','velocity')]
lo,hi=np.array([j['limits'] for j in joints]).T
amp=np.array([.15,.18,.22,.22,.135,.12]*2)
def com(x):
    t=torch.as_tensor(x,dtype=torch.float64)
    p,R,*_=fk(t[:,:3],t[:,3:12].reshape(-1,3,3),t[:,12:15],t[:,15:18],t[:,18:49],t[:,49:])
    return np.average(p.numpy()+np.einsum('tnij,nj->tni',R.numpy(),centres),axis=1,weights=mass)
def bouts(air):
    d=np.diff(np.r_[0,air,0])
    return [(int(i),int(j)) for i,j in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)) if j-i>=2]
def fit(c):
    # De-trend gravity. A free COM requires constant horizontal speed and linear de-trended z.
    t=np.arange(len(c))/30.
    q=c.copy();q[:,2]+=4.905*t*t
    A=np.column_stack((np.ones(len(t)),t))
    coeff=np.linalg.lstsq(A,q,rcond=None)[0]
    residual=q-A@coeff
    return dict(ballistic_mm=float(np.linalg.norm(residual,axis=1).max()*1000),
                vertical_fit_acc=float(np.polyfit(t,c[:,2],2)[0]*2),
                required_vz=float(coeff[1,2]))
def audit():
    p=plan(None)
    manifest=read(BASE.parent/'U46/library/manifest.json')
    runs=[archives(BASE/m/'eval') for m in ['baseline','selected']]
    for d,pl,s,a,h in runs:
        assert pl==p and s['model']==protocol(d.parent)['model']
    meta=read(BASE/'formal/meta.json')
    cover=np.array([json.loads(line)['slots'] for line in (BASE/'formal/coverage.jsonl').read_text().splitlines()])
    assert list(meta)==list(p)[:1000] and cover.shape==(480,1000,3)
    counts=cover.sum((0,2));steps=dict(zip(meta,counts.tolist()))
    rows=[];signals=[]
    for k,v in p.items():
        token=k.split('_')[-1]
        m=manifest[token]
        assert digest(Path(v['path']))==v['ref_hash']==m['ref_hash']
        with np.load(v['path']) as src:x=src['x']
        n=m['native_steps'];z=features(x)[:n,350:372:3].reshape(n,2,4).min(2)
        low=z.min(1);peak=int(low.argmax())
        intervals=bouts(low>.03)
        tag=group(v) or '其他'
        a,b=[s[2]['items'][k] for s in runs]
        row=dict(id=k,split='train' if k in meta else 'held',category=tag,name=v['name'],source=m['source'],dataset=m['original']['dataset'],
                 frames=n,peak_cm=float(low.max()*100),air=sum(j-i for i,j in intervals),events=len(intervals),
                 samples=steps.get(k,0),u467=sum(a['outcomes']),u468=sum(b['outcomes']),terminated=int(sum(i<b['planned'] for i in b['durations'])),
                 completion=b['steps']/b['planned'],first_steps=b['durations'][0],reason='+'.join(b['movie']['fail']))
        rows.append(row)
        if tag=='其他' and not intervals:continue
        q=x[:n,18:49]
        qd=x[:n,49:80]
        row.update(limit_violation_rad=float(np.maximum(0,np.maximum(lo-q,q-hi)).max()),
                   ref_speed=float(np.abs(qd[:,leg]).max()),fd_speed=float(np.abs(np.diff(q[:,leg],axis=0)).max()*30),
                   over_speed=int((np.abs(qd[:,leg])>speed[leg]+1e-4).any(1).sum()))
        if intervals:
            i,j=max(intervals,key=lambda ij:low[slice(*ij)].max())
            row.update(takeoff=i,landing=j,flight_frames=j-i)
            c=com(x)
            if j-i>=5:row.update(fit(c[i:j]))
            row['ref_vz']=float((c[i+1,2]-c[i-1,2])*15) if i>0 else None
            row['peak_frame']=peak
            for ii,run in enumerate(runs):
                item=run[2]['items'][k]
                with np.load(run[0]/(k+'.npz')) as f:
                    end=np.array(item['durations'])
                    row['reach'+str(ii)]=int((end>=i).sum())
                    row['post'+str(ii)]=int((end>=j+11).sum())
                    row['pre'+str(ii)]=int((end<i).sum())
                    row['arc'+str(ii)]=int(((end>=i)&(end<j)).sum())
                    row['land'+str(ii)]=int(((end>=j)&(end<j+12)).sum())
                    row['late'+str(ii)]=int(((end>=j+12)&(end<item['planned'])).sum())
                    if i>0 and len(f['x'])>i+1:
                        actual=com(f['x'])
                        row['vz'+str(ii)]=float((actual[i+1,2]-actual[i-1,2])*15)
                    if ii==1:
                        row['unloaded_frames']=int((f['force'][max(0,i-1):j-1]<15).all(1).sum())
                        if len(f['x'])>peak:
                            row['com_error_cm']=float((com(f['x'])[peak,2]-c[peak,2])*100)
        for run,model in zip(runs,['467','468']):
            d=run[0]/(k+'.npz')
            assert digest(d)==run[2]['items'][k]['movie']['sha256']
            with np.load(d) as f:
                state=f['states'][:-1];cmd=f['cmd']
                assert len(cmd)==len(state)
                base=x[1:len(cmd)+1,18:49]+np.maximum(0,kd/kp-.013)*x[1:len(cmd)+1,49:80]
                u=(cmd-base)[:,leg]/amp
                raw=(u-.32*np.vstack([np.zeros((1,12)),u[:-1]]))/.68
                assert np.abs(raw).max()<3.501
                demand=(np.clip(cmd,lo,hi)-state[:,13:44])*kp-state[:,44:75]*kd
                metrics={'angle_clip':np.abs(cmd-np.clip(cmd,lo,hi))[:,leg]>1e-5,'residual_cap':np.abs(raw)>3.499,
                         'pd_over':np.abs(demand[:,leg])>=cap[leg],'speed_cap':np.abs(state[:,44:75][:,leg])>=.99*speed[leg]}
                for window,sl in [('native',slice(0,n))]+([('push',slice(max(i-9,0),i)),('recover',slice(j-1,j+11))] if intervals else []):
                    size=len(cmd[sl])
                    if not size:continue
                    signals.append(dict(id=k,split=row['split'],category=tag,model=model,window=window,n=size,
                                   **{name:int(mask[sl].any(1).sum()) for name,mask in metrics.items()}))
    for name,data in [('motion',rows),('drive',signals)]:
        with (U/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            w=csv.DictWriter(stream,list(dict.fromkeys(key for row in data for key in row)))
            w.writeheader();w.writerows(data)
    save(U/'diagnosis.json',dict(mass=float(mass.sum()),rows=rows,signals=signals))
    print(len(rows),len(signals))
if __name__=='__main__':audit()
