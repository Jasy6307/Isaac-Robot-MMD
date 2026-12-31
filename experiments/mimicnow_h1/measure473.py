"""Cross-check 120Hz load, projected joint effort and limit data against independent 30Hz archives."""
from eval473 import ARMS, U,protocol,read,digest,save,np
from movie444 import archives
from src.robot import load
from pathlib import Path
import csv
rig=load();legs=np.r_[5:11,18:24]
kp,kd,limits,vmax,cap=[np.array([v[k] for v in rig['joints']]) for k in ('kp','kd','limits','velocity','effort')]
lo,hi=limits.T
def tab(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    import torch
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(2)
    qa=read(U/'lock.json')['quality']
    results={};rows=[];axes=[];compare=[];hashes={};anomalies=[];peaks=[]
    for tag in ARMS:
        folder=U/'final'/tag
        d,p,s,a,h=archives(folder/'eval')
        assert all(s[k]==v for k,v in protocol(folder).items())
        if tag=='base':baseline=s
        assert s['model']==baseline['model'] and list(s['items'])==list(baseline['items'])
        samples=0;phases={};peakforce=0
        mats=[]
        for k,v in s['items'].items():
            file=folder/'sensor'/(k+'.npz')
            hashes[str(file.relative_to(U))]=digest(file)
            token=k.split('_')[1]
            assert v['slot']==baseline['items'][k]['slot']
            from src.motion_library import geometry
            with np.load(p[k]['path']) as lib:
                air=lib['flight'];z=geometry(lib['x'][:-60].astype(float))[2][...,2].min((1,2))
                assert np.array_equal(air,z>.01)
            with np.load(file) as t:
                tau,q,vel,F,cmd,target=[t[j] for j in ('tau','q','qd','force','cmd','target')]
            n=v['planned'];dur=np.array(v['durations']);assert tau.shape==(4*n,16,31)
            assert all(np.isfinite(arr).all() for arr in (tau,q,vel,F,cmd,target))
            assert np.allclose(target,np.clip(cmd,lo,hi),atol=2e-6)
            valid=np.arange(4*n)[:,None]<4*dur
            # Preserve signed readings, including tiny deviations on near-zero contacts.
            if F[valid][:,:,2].min()<0 or np.max(abs(F[valid][:,:,:2]))>1.e-5:
                print('contact residual',tag,k,F[valid][:,:,2].min(),np.max(abs(F[valid][:,:,:2])))
            with np.load(d/(k+'.npz')) as data:
                end=dur[0]
                np.testing.assert_allclose(data['force'],F[:4*end,0,:,-1].reshape(-1,4,2).mean(1),atol=.002)
                np.testing.assert_allclose(data['states'][1:,13:44],q[3:4*end:4,0],atol=2e-6)
                np.testing.assert_allclose(data['states'][1:,44:],vel[3:4*end:4,0],atol=2e-6)
                np.testing.assert_allclose(data['cmd'],cmd[:4*end:4,0],atol=2e-6)
                init=data['initial']
                roots=data['roots']
                with np.load(U/'final/base/eval'/(k+'.npz')) as old:
                    np.testing.assert_array_equal(data['origins'],old['origins'])
                    np.testing.assert_allclose(init,old['initial'],rtol=0,atol=1e-5)
            previous=np.concatenate([init[None,:,13:44],q[:-1]])
            prevvel=np.concatenate([init[None,:,44:],vel[:-1]])
            request=kp*(target-previous)-kd*prevvel
            force=F[...,2]
            valid=np.arange(4*n)[:,None]<4*dur
            samples+=int(valid.sum())
            suspect=(force.min(-1)<-.1)&valid
            for t,r in zip(*np.where(suspect)):
                anomalies.append(dict(variant=tag,id=k,substep=int(t),replica=int(r),force=F[t,r].tolist()))
            trip=np.max(np.abs(target-cmd),axis=-1)>1e-5
            slot=np.arange(4*n)[:,None]//4+1
            bouts=list(zip(np.flatnonzero(np.diff(np.r_[0,air,0])==1),np.flatnonzero(np.diff(np.r_[0,air,0])==-1)))
            i,j=max(bouts,key=lambda ij:max(z[slice(*ij)]))
            high=z.max()>.1
            before=(slot>=i-8)&(slot<=i)
            after=(slot>=j)&(slot<j+12)
            for label,mask in [('all',valid),('push',valid&before),('landing',valid&after)]:
                if not mask.any():continue
                # Statistics by substep, counting a simultaneous event only once.
                def legmax(arr):return arr[mask][:,legs].max(1)
                joint=np.abs(tau[mask][:,legs])
                record=dict(variant=tag,id=k,phase=label,high=bool(high),samples=int(mask.sum()),
                    angle_clip=int((legmax(abs(target-cmd))>1.e-5).sum()),
                    angle_out=int((legmax(np.maximum(q-hi,lo-q))>1.e-4).sum()),
                    velocity_near=int((legmax(abs(vel)/vmax)>=.99).sum()),
                    demand_at_cap=int((legmax(abs(request)/cap)>=1).sum()),
                    measured_near=int((joint.max(1)>=118.8).sum()),measured_over=int((joint.max(1)>120.1).sum()),
                    tau_peak=float(joint.max()),force_peak=float(force[mask].sum(1).max()))
                rows.append(record)
                if high:
                    for index in legs:
                        effort=np.abs(tau[:,:,index][mask])
                        axes.append(dict(variant=tag,id=k,phase=label,joint=rig['joints'][index]['name'],samples=len(effort),
                            tau_peak=float(effort.max()),tau_p95=float(np.percentile(effort,95)),over=int((effort>120.1).sum()),
                            clip=int((np.abs(cmd[:,:,index]-target[:,:,index])[mask]>1e-5).sum())))
            for label,mask in [('push',before),('landing',after)]:
                complete=(mask&valid&~suspect).sum(0)==mask.sum()
                imp=(force*mask[...,None]).sum(0)/120.
                for index in np.flatnonzero(complete):
                    mats.append(dict(id=k,phase=label,index=int(index),left=float(imp[index,0]),right=float(imp[index,1]),high=bool(high)))
            # Flight proxy: at least 6 consecutive substeps of bilateral unloading
            # within the principal reference event, excluding terminated prefixes.
            unloaded=valid&(slot>=i)&(slot<j)&(force.sum(-1)<10)
            lifted=np.lib.stride_tricks.sliding_window_view(unloaded,6,axis=0).all(-1).any(0)
            # Bound the result with the suspect substep both loaded and unloaded.
            assert np.array_equal(lifted,np.lib.stride_tricks.sliding_window_view(unloaded&~suspect,6,axis=0).all(-1).any(0))
            # FK on every replica at the principal event, aligned to post-step q.
            roots=roots[i-1:j-1].reshape(-1,10)
            sample=np.zeros((len(roots),80))
            sample[:,:3]=roots[:,:3]
            sample[:,3:12]=Rotation.from_quat(roots[:,[4,5,6,3]]).as_matrix().reshape(-1,9)
            sample[:,18:49]=q[3::4][i-1:j-1].reshape(-1,31)
            heights=geometry(sample)[2][...,2].min((1,2)).reshape(j-i,16)
            present=np.arange(i,j)[:,None]<=dur
            actual=np.where(present,heights,0).max(0)
            clear=lifted&(actual>.01)
            half=clear&(actual>=z[i:j].max()*.5)
            b=np.asarray(baseline['items'][k]['outcomes'],bool)
            c=np.asarray(v['outcomes'],bool)
            for rep in range(16):
                peaks.append(dict(variant=tag,id=k,group=p[k]['group'],replica=rep,begin=i,end_exclusive=j,
                    reached=bool(present[:,rep].any()),full=bool(present[:,rep].all()),reference_m=float(z[i:j].max()),
                    actual_m=float(max(0,actual[rep])) if present[:,rep].any() else None,
                    clear=bool(clear[rep]),half=bool(half[rep]),passed=bool(c[rep])))
            compare.append(dict(variant=tag,group=p[k]['group'],gains=int((c&~b).sum()),losses=int((b&~c).sum()),
                lift=int(lifted.sum()),clear=int(clear.sum()),half=int(half.sum()),half_pass=int((half&c).sum()),stable=int((clear&(dur>=j+11)).sum()),id=k,high=bool(high),success=sum(v['outcomes']),steps=v['steps'],planned=n,reach=int((dur>=j+11).sum())))
        results[tag]=dict(samples=samples,model=s['model'],hashes=h,positions=sum(sum(v['outcomes']) for v in s['items'].values()),
            passed=sum(v['pass_rate']>=.5 for v in s['items'].values()),impulses=mats)

    tab(U/'substeps.csv',rows);tab(U/'joints.csv',axes);tab(U/'comparison.csv',compare)
    tab(U/'peaks.csv',peaks)
    tab(U/'impulses.csv',[dict(variant=k,**item) for k,v in results.items() for item in v['impulses']])
    for v in results.values():del v['impulses']
    save(U/'sensors.json',dict(arms=results,hashes=hashes,anomalies=anomalies))
    for group in ['new','high','prior']:
        for arm in ARMS:
            r=[v for v in compare if v['variant']==arm and (v['group']=='prior')==(group=='prior') and (group!='high' or v['high'])]
            push=[v for v in rows if v['variant']==arm and v['phase']=='push' and v['id'] in {j['id'] for j in r}]
            print(group,arm,len(r),sum(j['success']>=8 for j in r),*[sum(j[k] for j in r) for k in ['success','gains','losses','lift','clear','half','half_pass','stable','reach']],*[sum(j[k] for j in push) for k in ['samples','angle_clip','demand_at_cap','measured_near']])
if __name__=='__main__':run()

