"""Cross-check 120Hz load, projected joint effort and limit data against independent 30Hz archives."""
from eval470 import U,protocol,read,digest,save,np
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
    qa=read(U/'refs/quality.json')
    results={};rows=[];axes=[];compare=[];hashes={}
    for tag in ('original','repaired'):
        folder=U/'paired'/tag
        d,p,s,a,h=archives(folder/'eval')
        assert all(s[k]==v for k,v in protocol(folder).items())
        if tag=='original':baseline=s
        assert s['model']==baseline['model'] and list(s['items'])==list(baseline['items'])
        samples=0;phases={};peakforce=0
        mats=[]
        for k,v in s['items'].items():
            file=folder/'sensor'/(k+'.npz')
            hashes[str(file.relative_to(U))]=digest(file)
            token=k.split('_')[1]
            assert v['slot']==baseline['items'][k]['slot']
            with np.load(qa[token]['source']) as lib:
                air=lib['flight'];z=lib['sole'][...,2].min((1,2))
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
            previous=np.concatenate([init[None,:,13:44],q[:-1]])
            prevvel=np.concatenate([init[None,:,44:],vel[:-1]])
            request=kp*(target-previous)-kd*prevvel
            force=F[...,2]
            valid=np.arange(4*n)[:,None]<4*dur
            samples+=int(valid.sum())
            assert np.min(force[valid])>=-.1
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
                complete=(mask&valid).sum(0)==mask.sum()
                imp=(force*mask[...,None]).sum(0)/120.
                for index in np.flatnonzero(complete):
                    mats.append(dict(id=k,phase=label,index=int(index),left=float(imp[index,0]),right=float(imp[index,1]),high=bool(high)))
            compare.append(dict(variant=tag,id=k,high=bool(high),success=sum(v['outcomes']),steps=v['steps'],planned=n,reach=int((dur>=j+11).sum())))
        results[tag]=dict(samples=samples,model=s['model'],hashes=h,positions=sum(sum(v['outcomes']) for v in s['items'].values()),
            passed=sum(v['pass_rate']>=.5 for v in s['items'].values()),impulses=mats)
    imp=[]
    for ph in ('push','landing'):
        def values(side):
            return {(v['id'],v['index']):v for v in results[side]['impulses'] if v['phase']==ph and v['high']}
        x,y=values('original'),values('repaired')
        for k in sorted(x.keys()&y.keys()):
            imp.append(dict(phase=ph,id=k[0],position=k[1],original=x[k]['left']+x[k]['right'],repaired=y[k]['left']+y[k]['right']))
        a0=[v for v in imp if v['phase']==ph]
        print(ph,len(x),len(y),len(a0),[np.mean([v[m] for v in a0]) for m in results])
    for tag,r in results.items():
        print(tag,r['samples'],r['positions'],r['passed'])
        for label in ['all','push','landing']:
            rr=[v for v in rows if v['phase']==label and v['variant']==tag and v['high']]
            print(label,{k:sum(v[k] for v in rr) for k in list(rr[0])[4:-2]},max(v['tau_peak'] for v in rr))
    save(U/'sensors.json',dict(results=results,files=hashes))
    for file,data in [('substeps',rows),('joints',axes),('impulses',imp),('matched',compare)]:tab(U/(file+'.csv'),data)
if __name__=='__main__':run()
