"""CPU invariants for the posture interface; no Isaac startup."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from src.u444 import TWIST,initialize,obs,relative,NA,NOBS
from src.u41 import obs as original
from bank444 import load

@torch.no_grad()
def check():
    torch.set_num_threads(2)
    torch.manual_seed(4441)
    model,critic,teacher=initialize('cpu')
    bank,meta=load('cpu')
    rows=bank.data[::17]
    states=rows[:,80:155].clone()
    assert relative(states,rows).abs().max()<1.e-5
    # Test out-of-plane rotations and arbitrary yaw. Compare against full matrix products.
    tilt=Rotation.random(len(states),random_state=4441)
    q=tilt.as_quat()[:,[3,0,1,2]]
    states[:,3:7]=torch.as_tensor(q,dtype=states.dtype)
    actual=relative(states,rows)
    r=rows[:,3:12].numpy().reshape(-1,3,3).transpose(0,2,1)@tilt.as_matrix()
    expected=np.stack((r[:,2,1],r[:,2,0],r[:,1,0],1-r[:,0,0]),1)
    rot=float(np.abs(actual.numpy()-expected).max())
    assert rot<1.e-6
    p=torch.zeros(len(states),NA)
    x=obs(states,rows[:,:348],p)
    assert x.shape[1]==NOBS and torch.equal(x[:,:283],original(states,rows[:,:348],p))
    masked=x[:,:283].clone()
    masked[:,TWIST]=0.
    delta=float((model(x)-teacher(masked)).abs().max())
    assert delta<.00002
    model.gain.fill_(1.)
    assert model.adapt(x)[:,TWIST].abs().max()<=.5
    assert torch.equal(model.adapt(x)[:,9:13],x[:,9:13])
    assert torch.equal(model.net[0].weight[:,TWIST],torch.zeros_like(model.net[0].weight[:,TWIST]))
    controls=torch.randn_like(p)
    target=model.command(controls,p,rows)[0]
    assert torch.equal(teacher.command(controls,p,rows)[0],target)
    assert torch.equal(target[:,[15,28]],rows[:,[33,46]]+rows[:,[64,77]]*model.lead[[15,28]])
    print('PASS',len(rows),'SO(3) comparisons; max tilt component error',rot,'initial deviation',delta)
if __name__=='__main__':check()
