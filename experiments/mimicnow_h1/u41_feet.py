"""Support diagnostics supplemental to the fixed U4.0 acceptance rule."""
from pathlib import Path
import numpy as np,json,torch
from scipy.spatial import ConvexHull

root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
out=root/'U41eval'
data=json.loads((out/'result.json').read_text(encoding='utf8'))
stats={}
for k,v in data['metrics'].items():
    ref=np.load(root/('U41refs' if k[0] in 'CS' else 'U41blind')/(k+'.npz'))
    # The reference QA contains active samples only. The library keeps 60 extra hold steps.
    raw=ref['sole']
    assert len(raw)==v['active_steps']+1
    r=np.concatenate((raw[1:],np.repeat(raw[-1:],60,axis=0)),axis=0)
    z=r[...,2].min(-1)
    trace=torch.load(out/(k+'.pt'),map_location='cpu',weights_only=True)
    pos=trace['sole'][:,0].numpy()
    actual=pos[...,2].min(-1)
    force=trace['contact'][:,0,:,:,2].mean(1).numpy()
    n=len(pos)
    assert n==v['steps'] and len(r)==v['planned']
    a=min(n,v['active_steps'])
    c=ref['com'][-1,:2]
    pts=r[-1][r[-1,...,2]<.01,:2]
    margin=None
    if len(pts)>2 and np.linalg.matrix_rank(pts-pts[0])==2:
        mat=ConvexHull(pts).equations
        margin=float(-(mat[:,:2]@c+mat[:,2]).max())
    swing=z[:a]>.03
    clear=(actual[:a]>.015)&(force[:a]<5)
    stance=z[:a]<.005
    near=(pos[...,2]<.01)&(force[:,:,None]>5)
    planted=near[1:]&near[:-1]
    speed=np.linalg.norm(np.diff(pos[...,:2],axis=0),axis=-1)*30
    drift=speed[planted]
    result=dict(passed=v['passed'],active_steps_measured=a,reference_hold_support_margin_m=margin,
        close_contact_mps=float(drift.mean()) if len(drift) else None,
        close_contact_p95_mps=float(np.quantile(drift,.95)) if len(drift) else None,
        target_clear_foot_frames=int(swing.sum()),actual_clear_in_swing=int((swing&clear).sum()),
        target_stance_foot_frames=int(stance.sum()),loaded_in_stance=int((stance&(force[:a]>5)).sum()),
        foot_height_mae_m=float(abs(actual[:a]-z[:a]).mean()),
        active_sole_error_xy_m=float(np.linalg.norm((pos[:a]-r[:a])[...,:2],axis=-1).mean()),
        target_peak_active_m=z[:a].max(0).tolist(),measured_peak_active_m=actual[:a].max(0).tolist(),
        target_end_m=z[-1].tolist(),end_m=actual[-1].tolist() if n==len(z) else None,
        hold_contact_fraction=(force[-60:]>5).mean(0).tolist() if n==len(z) else None,
        hold_min_height_m=actual[-60:].min(0).tolist() if n==len(z) else None)
    stats[k]=result
    if v['passed'] and (swing.sum()>20 and (swing&clear).sum()<.65*swing.sum() or result['active_sole_error_xy_m']>.10):
        print(k,'inspect',int(swing.sum()),int((swing&clear).sum()),round(result['active_sole_error_xy_m'],3))
(out/'feet.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
