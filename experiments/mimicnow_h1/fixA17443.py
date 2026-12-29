"""Local re-projection for A17. No policy or evaluation data used."""
from prep443 import U, HERE, Path, np, digest, save, read
import argparse
import io
from unittest.mock import patch
import torch

import retarget443
import refine443
import project43
import stop443
from stop443 import settle
from src import u4_check
from src.u4_ik import norm, speeds
from flight443 import one_thread
from subframe443 import scan


BASE = U/'r7/A17.npz'
PIN = '11ab3f829c8bc1f3b8a6d7109becfb002cdcbe09a7ec8465cf947afd09c8ff25'

def braking(*args, trial):
    x,p0,c,target,flight,h,arm = settle(*args)
    if trial:
        # Move the first transfer forward so the planted right foot need not
        # remain far behind the body while the two femurs pass one another.
        a, b, span = {1:(113,122,.25), 2:(114,122,.25), 3:(113,121,.30),
                      4:(114,123,.32)}[trial]
        t = np.arange(109,135)
        old = np.interp(t,[109,a,b,134],[109,116,124,134])
        w = (old%1)[:,None,None,None]
        p = np.floor(old).astype(int)
        target[t] = (1-w)*target[p] + w*target[p+1]
        target[t,0,:,0] -= np.interp(t,[109,a,b,134],[0,span,span,0])[:,None]
        target[t,0,:,1] += np.interp(t,[109,a,b,134],[0,.05,.05,0])[:,None]
        target[t,1,:,0] -= np.interp(t,[109,a,b,134],[0,0,.12,.12])[:,None]
        target[135:,1,:,0] -= .12*(1-stop443.rising(np.arange(1,18)/11))[:,None]
        c[t,0] = ((t>=a)&(t<=b))|(t==134)
        c[t,1] = (t<=a)|(t>=b)
        h[110:] = target[110:,...,2].min(-1)
    return x,p0,c,target,flight,h,arm


def refine(k, x0, p0, c, target, flight, arm, n, mode, settings, trial):
    assert k == 'A17' and n == 110 and len(c) == 152 and mode == 7 and digest(BASE) == PIN
    with np.load(BASE, allow_pickle=False) as src:
        x = src['x'][:-60].astype(float)
        assert np.array_equal(src['flight'], flight) and np.array_equal(c[:n], src['planned_stance'][:n])
        assert np.allclose(target[:n, ..., 2].min(2), src['adjusted_heights'][:n])
    t = np.arange(len(x))
    # Left arm clearance near the first crossing, and lateral abduction of the
    # unweighted left femur at the transition to the synthetic run-out.
    x[:, 30] -= .072*np.exp(-.5*((t-1.5)/2.)**2)
    x[:, 24] -= .142*np.exp(-.5*((t-110.5)/1.5)**2)
    if trial:
        start=86
        a,b=np.flatnonzero(c[110:131].all(1))+110
        time=np.interp(t,[0,101,a,b,134,151],[0,101,116,124,134,151])
        for k in project43.cols[3:]:
            x[:,k]=np.interp(time,t,x[:,k])
        x[-1]=x[-2]
        settings.update(cycles=18,polish=14,lock_xy=110.,moment=2.,pair_weight=105.,gap_weight=95.,
            foot_gap=.022,step_scale=.68,vel_weight=.6,replan=True,hold_tail=True,
            tol=np.array([.042,.048,.069]),clearance_pairs=('left_hip_pitch/right_hip_pitch',))
        y=project43.project(x[start:],p0[start:],c[start:],target[start:],flight[start:],**settings)
        blend=stop443.rising((t[start:]-start)/11)[:,None]
        x[start:] += blend*(y-x[start:])
        # After the transfer is moved, re-clear the swing leg at its new
        # crossing. Do not change the support leg or move the pelvis here.
        crossing = {1:108.5, 2:109.5, 3:109., 4:109.5}[trial]
        x[:, 24] -= .14*np.exp(-.5*((t-crossing)/1.9)**2)
    return x


def solve(trial, commit=False):
    source = read(U/'sources.json')['A17']
    with patch.object(stop443, 'settle', lambda *args: braking(*args, trial=trial)), \
         patch.object(refine443, 'refine', lambda *args: refine(*args, trial=trial)), \
         patch.object(u4_check, 'linprog', one_thread):
        arr, result = retarget443.build('A17', source, 7)
    q = result['qa']
    x = arr['x']
    ratio = float(np.max(np.abs(np.diff(x[:, 18:49], axis=0))*30/speeds))
    t = source['steps']
    sole = arr['sole'][:t+1]
    near = (sole[:-1, ..., 2] < .01) & (sole[1:, ..., 2] < .01)
    slip = norm(np.diff(sole[..., :2], axis=0))*30.
    buf = io.BytesIO()
    np.savez(buf, **arr)
    buf.seek(0)
    guard = scan(buf)
    q.update(native_slip_mps=float(slip[near].mean()), tail_id=float(arr['id_ok'][t-1:].mean()),
             tail_interior_id=float(arr['id_ok'][t+1:].mean()), finite_difference_speed_ratio=ratio,
             intermediate_mm=guard['intermediate_mm'])
    print(trial, {k:round(q[k], 5) for k in ('id_feasible','native_id','tail_id','tail_interior_id',
          'root_shift_cm','sole_rms_cm','slip_mps','max_depth_mm','intermediate_mm',
          'finite_difference_speed_ratio')}, 'failed', np.flatnonzero(~arr['id_ok'])+1,
          q['warnings'], 'hits', list(guard['hits']), flush=True)
    if not commit:
        return
    assert trial == 4
    assert not q['warnings'] and q['native_slip_mps'] <= .10
    assert min(q['native_id'], q['tail_id'], q['id_feasible'], q['tail_interior_id']) >= .80
    assert not guard['above_1mm'] and q['max_depth_mm'] <= 1 and ratio <= 1.00001
    folder = U/'r9'
    folder.mkdir(exist_ok=True)
    path = folder/'A17.npz'
    with path.open('xb') as stream:
        stream.write(buf.getbuffer())
    result.update(mode=9, ref_hash=digest(path), parent=PIN, method=digest(Path(__file__)),
                  trial=trial, subframe=guard, original_support_transfers=[116,124],
                  new_support_transfers=[114,123], tail_id_range=[109,150],
                  inputs={k: digest(HERE/k) for k in ('retarget443.py','stop443.py','project43.py',
                              'wrench43.py','flight443.py','subframe443.py','src/u4_check.py')})
    save(path.with_suffix('.json'), result)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('trial', type=int, nargs='?', default=4, choices=[0,1,2,3,4])
    cli.add_argument('--commit', action='store_true')
    args = cli.parse_args()
    solve(args.trial, args.commit)
