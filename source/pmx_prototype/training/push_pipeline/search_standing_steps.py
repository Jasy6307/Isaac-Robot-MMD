"""Find successful omnidirectional standing step demonstrations near the measured limit."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import source_layout
import search_steps
from anon_push_waveforms import horizontal_axes
from standing_seed import controlled_joints
from trials import read_batch
from unified_walk_run_reference import sample_vectorized


def designs(frontier, checkpoint, seed, onsets):
    rng = np.random.default_rng(seed)
    options = {direction: [] for direction in search_steps.DIRECTIONS}
    for folder in frontier:
        protocol, rows = read_batch(folder)
        if protocol['inputs_sha256'].get(str(checkpoint)) != search_steps.digest(checkpoint):
            raise ValueError('The step search requires the measured standing checkpoint')
        phases = protocol['gait_phase_samples']
        for phase in range(phases):
            for direction in options:
                misses = [row['impulse_m_s'] for row in rows if row['phase_bin'] == str(phase)
                          and row['direction'] == direction and row['impulse_m_s'] >= .30
                          and row['paired_control_recovered'] and not row['recovered']]
                if misses:
                    onset = (phase/phases + protocol['phase_offset_cycles'] + rng.uniform(.012,.046))%1
                    heading = search_steps.DIRECTIONS.index(direction)*45 + protocol['angle_offset_degrees']
                    limit = min(misses)
                    options[direction].append(dict(case='stand', phase=onset,
                        direction=float((heading+rng.uniform(-7.,7.))%360),
                        strength=float(limit*rng.uniform(.91,1.02))))
    result = []
    for group in options.values():
        rng.shuffle(group)
        result.extend(group[:onsets])
    if not result:
        raise ValueError('The grid has no recoverable clean stance adjacent to a failed push')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--frontier', nargs=2, type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--onsets', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.prior = args.base = args.base.resolve()
    args.designs = designs(args.frontier,args.base,args.seed,args.onsets)
    reference_start = len(search_steps.VARIANTS)
    reference = tuple((speed,phase,cadence,duration,strength,0.)
                      for speed,strength in ((.25,.82),(.43,.88),(.60,.92))
                      for phase in (0.,.25,.5,.75)
                      for cadence,duration in ((1.5,.80),(1.9,1.16)))
    search_steps.VARIANTS += reference
    search_steps.GROUP_SIZE = len(search_steps.VARIANTS)+2

    class StandingStepSearch(search_steps.StepSearch):
        def __init__(self,env,configs,prior):
            super().__init__(env,configs,prior)
            self.lower = self.torch.tensor(controlled_joints(env.names),device=env.device)

        def action(self,frame,onset,observation,base):
            torch,env = self.torch,self.env
            age = (frame-onset)*env.dt
            reference_ids = self.variant_ids >= reference_start
            variants = self.variant_ids
            self.variant_ids = torch.where(reference_ids,-1,variants)
            answer = super().action(frame,onset,observation,base)
            self.variant_ids = variants
            ids = ((onset >= 0) & (age > 0.) & (age < 1.25) & reference_ids).nonzero().flatten()
            if not len(ids):
                return answer
            age = age[ids]
            speed,phase,cadence,duration,strength,_ = self.params[ids].unbind(-1)
            forward,left = horizontal_axes(env.root[ids,3:])
            direction = self.push_xy[ids]
            command = torch.stack(((forward*direction).sum(-1)*speed,
                                   (left*direction).sum(-1)*speed,torch.zeros_like(speed)),dim=1)
            weight = (age/.095).clamp(0.,1.) * ((duration-age)/.23).clamp(0.,1.) * strength
            walking = sample_vectorized(env.motion,phase+cadence*age,command,env.cfg,
                                        joint_positions_only=True)['q'][:,env.q_order]
            idle = env.sample_reference(env.phase[ids],ids,joint_positions_only=True)['q'][:,env.q_order]
            correction = (walking-idle)/env.cfg['imitation_residual_scale']
            if answer is base:
                answer = base.clone()
            answer[ids[:,None],self.lower] = (base[ids][:,self.lower] +
                                              weight[:,None]*correction[:,self.lower]).clamp(-2.,2.)
            return answer

    search_steps.StepSearch = StandingStepSearch
    args.output.mkdir()
    search_steps.run(args)


if __name__ == '__main__':
    main()
