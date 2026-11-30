"""Add a zero-initialized 23-joint standing-recovery residual to a frozen policy."""

import copy
from pathlib import Path
import sys

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import source_layout
from anon_recovery_actor import RecoveryActor
from training.push_pipeline import campaign as p


def controlled_joints(names):
    return [index for index,name in enumerate(names) if any(part in name for part in
            ('waist_', '_hip_', '_knee_', '_ankle_', '_shoulder_', '_elbow_'))]


def prepare(baseline, destination, names):
    from rsl_rl.models import MLPModel

    torch.manual_seed(702)
    torch.set_num_threads(4)
    actor = p.read(baseline.with_name('agent_config.json'))
    env = p.read(baseline.with_name('env_config.json'))
    state = torch.load(baseline,map_location='cpu',weights_only=True)
    params = copy.deepcopy(actor['actor'])
    del params['class_name']
    tensor = torch.randn(192,248)
    tensor[:96,9:12] = 0.
    probe = TensorDict({'policy':tensor},batch_size=[len(tensor)])
    original = MLPModel(probe,actor['obs_groups'],'actor',31,**copy.deepcopy(params)).eval()
    original.load_state_dict(state['actor_state_dict'])
    indices = controlled_joints(names)
    recovery = dict(standing_only=True,joint_indices=indices,freeze_gate=True)
    adapted = RecoveryActor(probe,actor['obs_groups'],'actor',31,recovery,**params).eval()
    mismatch = adapted.load_state_dict(state['actor_state_dict'],strict=False)
    if mismatch.unexpected_keys or any(not key.startswith('correction.') for key in mismatch.missing_keys):
        raise ValueError('Unsupported walking actor checkpoint')
    with torch.no_grad():
        adapted.distribution.log_std_param[indices] = torch.tensor(.09).log()
        torch.testing.assert_close(original(probe),adapted(probe),rtol=0.,atol=0.)
        exported = torch.jit.script(adapted.as_jit().eval())
        torch.testing.assert_close(adapted(probe),exported(tensor))
    env['guarded_recovery_actor'] = True
    actor['actor'].update(class_name='anon_recovery_actor:RecoveryActor',recovery=recovery)
    state['actor_state_dict'] = adapted.state_dict()
    destination.mkdir()
    p.write(destination/'agent_config.json',actor)
    p.write(destination/'env_config.json',env)
    p.write(destination/'seed.json',dict(source_inputs=p.checkpoint_inputs(baseline),joint_names=[names[i] for i in indices]))
    torch.save(state,destination/'policy_final.pt')
    torch.jit.save(exported,str(destination/'policy_jit.pt'))
