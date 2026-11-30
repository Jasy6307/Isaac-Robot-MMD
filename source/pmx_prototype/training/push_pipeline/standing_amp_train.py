"""Run the fixed standing force mix on the shared Anon PPO trainer."""

import argparse
import math
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
from torch import nn
from tensordict import TensorDict


SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE))
import source_layout  # Registers the training module locations.
import amp_motion_prior
import anon_push_recovery
import anon_standing_push
import retention_anchor
from amp_motion_prior import AMPMotionPrior, features
from anon_push_waveforms import horizontal_axes
from lateral_symmetry import AnatomicalMirror
from training.push_pipeline import campaign as p


class ConstantStandingPush:
    """Draw a constant waist force and a discrete duration using one fixed recipe."""

    def __init__(self, env, mass, link, settings):
        self.env, self.mass, self.link = env, mass, link
        self.hz = env.cfg["physics_hz"]
        self.force_bounds = tuple(settings["force_bounds_N"])
        durations = settings["duration_weights"]
        self.duration_names = [f"{float(key):.2f}s" for key in durations]
        self.duration_ticks = torch.tensor([round(float(key)*self.hz) for key in durations],device=env.device)
        self.duration_cdf = self.cdf(durations.values())
        directions = settings["azimuth_weights"]
        if len(directions) != 8:
            raise ValueError("The fixed mix requires eight horizontal sectors")
        self.azimuth_cdf = self.cdf(directions)
        bands = settings["long_force_bands"]
        self.band_names = [band["name"] for band in bands]
        self.band_cdf = self.cdf([band["weight"] for band in bands])
        self.band_bounds = torch.tensor([band["bounds_N"] for band in bands],device=env.device)
        self.hold_wrench = torch.zeros((env.num_envs,3),device=env.device)
        self.forces = torch.zeros((env.num_envs,env.robot.max_links,3),device=env.device)
        self.hold_total = torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
        self.hold_remaining = torch.zeros_like(self.hold_total)
        self.release_focus = torch.zeros_like(self.hold_total,dtype=torch.bool)
        self.duration_counts = torch.zeros(len(durations),dtype=torch.long,device=env.device)
        self.band_counts = torch.zeros(len(bands),dtype=torch.long,device=env.device)
        self.azimuth_counts = torch.zeros(8,dtype=torch.long,device=env.device)

    def cdf(self, weights):
        weights = torch.tensor(list(weights),device=self.env.device,dtype=torch.float32)
        return (weights.cumsum(0)/weights.sum()).contiguous()

    def reset(self, ids):
        self.hold_total[ids] = 0
        self.hold_remaining[ids] = 0
        self.release_focus[ids] = False

    def begin(self, ids, impulse, angle, sample):
        sector = torch.searchsorted(self.azimuth_cdf,sample(ids)).clamp_max(7)
        angle = sector * (math.pi/4.) + sample(ids,(-math.pi/8.,math.pi/8.))
        forward, left = horizontal_axes(self.env.root[ids,3:])
        direction = angle[:,None].cos()*forward + angle[:,None].sin()*left
        slots = torch.searchsorted(self.duration_cdf,sample(ids)).clamp_max(len(self.duration_names)-1)
        ticks = self.duration_ticks[slots]
        long = ticks == 2*self.hz
        bins = torch.searchsorted(self.band_cdf,sample(ids[long])).clamp_max(len(self.band_names)-1)
        band = self.band_bounds[bins]
        force = sample(ids,self.force_bounds)
        force[long] = band[:,0] + sample(ids[long])*(band[:,1]-band[:,0])
        self.hold_wrench[ids,:2] = force[:,None]*direction
        self.hold_total[ids] = ticks
        self.hold_remaining[ids] = ticks
        self.release_focus[ids] = long & (force>=62.) & (force<=109.)
        self.duration_counts.index_add_(0,slots,torch.ones_like(slots))
        self.azimuth_counts.index_add_(0,sector,torch.ones_like(sector))
        self.band_counts.index_add_(0,bins,torch.ones_like(bins))
        return force*ticks/(self.hz*self.mass[ids])

    def apply(self):
        self.forces[:,self.link] = self.hold_wrench*(self.hold_remaining[:,None]>0)
        self.env.robot.apply_forces_and_torques_at_position(self.forces,None,None,self.env.ids,True)
        self.hold_remaining.sub_(1).clamp_(min=0)

    def summary(self):
        durations = dict(zip(self.duration_names,self.duration_counts.tolist(),strict=True))
        bands = dict(zip(self.band_names,self.band_counts.tolist(),strict=True))
        if sum(bands.values()) != durations["2.00s"]:
            raise ValueError("Two-second force exposure does not match the fixed mix")
        return dict(constant_hold_counts=durations, two_second_force_counts=bands,
                    constant_hold_azimuth_counts=self.azimuth_counts.tolist())


class ReleasedStandingSteps(anon_standing_push.LoadedStandingSteps):
    """Credit a loaded catch step on the release clock and two-foot support as motion settles."""

    def __init__(self, recovery, settings):
        super().__init__(recovery.mass,recovery.env.dt)
        self.recovery = recovery
        self.release_steps = anon_standing_push.LoadedStandingSteps(recovery.mass,recovery.env.dt)
        self.landing_bonus = settings["landing_bonus"]
        self.settle_bonus = settings["settle_reward_per_s"]
        self.loaded_catch_steps = torch.zeros((),dtype=torch.long,device=recovery.env.device)

    def reset(self, ids):
        super().reset(ids)
        self.release_steps.reset(ids)

    def reward(self, active, age, landed, quality, speed, normal_force):
        base, caught, braking = super().reward(active,age,landed,quality,speed,normal_force)
        env = self.recovery.env
        spatial = self.recovery.spatial
        since_release = age-spatial.hold_total/spatial.hz
        released = (active & spatial.release_focus & (spatial.hold_remaining==0)
                    & (since_release>=-env.dt*.5))
        stepping = released & (since_release<=1.50) & (self.release_steps.paid<2)
        loaded_step, loaded, _ = self.release_steps.reward(stepping,since_release,landed,quality,speed,normal_force)
        self.loaded_catch_steps += loaded.sum()
        settle = released & (since_release>=.55) & (since_release<=2.60)
        load = normal_force.clamp_min(0.)/(9.81*self.mass[:,None])
        support = (load.amin(dim=1)/.17).clamp(0.,1.)*(load.sum(dim=1)/.70).clamp(0.,1.)
        yaw = env.logical_vel[:,2]
        tilt = env.gravity[:,:2].norm(dim=1)
        still = torch.exp(-(speed/.20).square()-(yaw/.30).square()-(tilt/.27).square())
        ramp = ((since_release-.55)/.32).clamp(0.,1.)
        return (base + self.landing_bonus*loaded_step + self.settle_bonus*env.dt*settle*ramp*support*still,
                caught,braking)


class StandingRecovery(anon_push_recovery.PushRecovery):
    def __init__(self, env, settings, seed):
        super().__init__(env,settings,seed)
        if not self.standing_only or not isinstance(self.spatial,ConstantStandingPush):
            raise ValueError("The standing curriculum requires constant-force standing rollouts")
        self.loaded_steps = ReleasedStandingSteps(self,settings["release_focus"])
        self.hold_weight = settings["sustained_balance_weight"]
        self.release_weight = settings["release_settle_weight"]
        self.release_fall_weight = settings["release_focus"]["fall_extra"]
        self.hold_falls = torch.zeros(2,dtype=torch.long,device=env.device)
        self.amp = None

    def reset(self, ids):
        super().reset(ids)
        if getattr(self,"amp",None) is not None:
            self.amp.reset(ids)

    def adjust_reward(self, reward, fallen):
        reward = super().adjust_reward(reward,fallen)
        env = self.env
        age = self.window-self.remaining
        duration = self.spatial.hold_total/self.spatial.hz
        load = self.spatial.hold_remaining>0
        current = (duration>0.) & (self.remaining>0.)
        loading = current & load & ~fallen
        after = current & ~load & ~fallen
        speed = env.logical_vel[:,:2].norm(dim=-1)
        yaw = env.logical_vel[:,2].abs()
        tilt = env.gravity[:,:2].norm(dim=-1)
        load_cost = (.7*((speed-.16)/.44).clamp(0.,1.).square() +
                     .2*((yaw-.20)/.80).clamp(0.,1.).square() +
                     .1*((tilt-.33)/.30).clamp(0.,1.).square())
        release_cost = (.7*(speed/.25).clamp(max=1.).square() +
                        .2*(tilt/.25).clamp(max=1.).square() +
                        .1*(yaw/.30).clamp(max=1.).square())
        reward -= env.dt*(self.hold_weight*loading*((age-.14)/.24).clamp(0.,1.)*load_cost +
                          self.release_weight*after*((age-duration)/.24).clamp(0.,1.)*release_cost)
        reward -= self.release_fall_weight*(current & ~load & fallen & self.spatial.release_focus)
        if self.amp is not None:
            stand = env.commands.abs().amax(dim=1)<.001
            braking = loading & stand & (age>=.20) & (age<.86)
            release = after & stand & (age-duration>=.04) & (age-duration<=1.35)
            reward += self.amp.reward((braking,release))
        return reward

    def record_falls(self, fallen):
        super().record_falls(fallen)
        considered = (self.spatial.hold_total>0) & (self.remaining>0.) & fallen
        load = self.spatial.hold_remaining>0
        self.hold_falls[0] += (considered & load).sum()
        self.hold_falls[1] += (considered & ~load).sum()

    def summary(self):
        result = super().summary()
        if (sum(result["constant_hold_counts"].values()) != result["pushes"]
                or result["standing_pushes"] != result["pushes"]):
            raise ValueError("Rollout exposure differs from the standing-only curriculum")
        result.update(falls_loaded_and_released=self.hold_falls.tolist(),
                      release_loaded_catch_steps=int(self.loaded_steps.loaded_catch_steps))
        if self.amp is not None:
            result["human_amp"] = dict(updates=self.amp.updates, fake_windows=self.amp.n_windows,
                                       active_frames=self.amp.active_frames.tolist(), **self.amp.stats)
        return result


class StandingRecoveryAMP(AMPMotionPrior):
    def __init__(self, env, settings):
        self.env = env
        self.device = env.device
        self.window = 4
        self.mirror = AnatomicalMirror.from_env(env)
        self.stages = ("braking", "release")
        with np.load(settings["expert"]) as styles:
            if not np.isclose(float(styles["dt"]), env.dt):
                raise ValueError("Human motion window and simulation time steps differ")
            if tuple(styles["key_names"]) != tuple(env.key_names):
                raise ValueError("Human motion and simulation use different landmark sets")
            if len(np.intersect1d(styles["training_subjects"], styles["holdout_subjects"])):
                raise ValueError("Training and holdout humans must be distinct")
            joint_ids = np.array([list(styles["joint_names"]).index(name) for name in env.names])
            d = env.num_dofs
            order = np.r_[np.arange(10), 10+joint_ids, 10+d+joint_ids, np.arange(10+2*d,10+2*d+24)]
            human = torch.from_numpy(styles["expert"][:,:,order]).to(env.device)
            test = torch.from_numpy(styles["holdout"][:,:,order]).to(env.device)
            split = torch.from_numpy(styles["phase"]).to(env.device)
            test_split = torch.from_numpy(styles["holdout_phase"]).to(env.device)
            stepped = torch.from_numpy(styles["stepped"]).to(env.device)
        if human.shape[1:] != (4,10+2*env.num_dofs+24) or not torch.isfinite(human).all():
            raise ValueError("Invalid human expert windows")
        human = torch.cat((human,self.mirror.amp(human)))
        split = split.repeat(2)
        stepped = stepped.repeat(2)
        self.feature_size = human.shape[-1]
        self.mean = human.mean((0,1))
        self.scale = human.std((0,1)).clamp_min(.045)
        self.feature_weights = torch.ones(self.feature_size,device=env.device)
        self.feature_weights[:10] = .65
        for i,name in enumerate(env.names):
            pose_weight = .65
            rate_weight = 1.2
            if name.startswith("waist") or "shoulder" in name or "elbow" in name:
                pose_weight,rate_weight = .85,1.45
            if "neck" in name or "wrist" in name or "forearm" in name:
                pose_weight,rate_weight = .15,.20
            self.feature_weights[10+i] = pose_weight
            self.feature_weights[10+d+i] = rate_weight
        self.feature_weights[10+2*d:] = .9
        flattened = human.flatten(1)
        self.real = [[flattened[(split==stage) & flag] for flag in (~stepped,stepped)] for stage in range(2)]
        if any(len(examples) < 80 for stage in self.real for examples in stage):
            raise ValueError("Not enough human stepping and non-stepping windows for both phases")
        self.test = [test[test_split==stage].flatten(1) for stage in range(2)]
        self.history = torch.zeros((env.num_envs,4,self.feature_size),device=env.device)
        self.count = torch.zeros(env.num_envs,dtype=torch.int64,device=env.device)
        self.pending = [[],[]]
        self.replay = [None,None]
        self.stats = {}
        self.updates = 0
        self.n_windows = [0,0]
        self.active_frames = torch.zeros(2,device=env.device,dtype=torch.int64)
        self.discriminator = nn.Sequential(nn.Linear(4*self.feature_size,256),nn.LeakyReLU(.2),
                                           nn.Linear(256,128),nn.LeakyReLU(.2),nn.Linear(128,2)).to(env.device)
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(),lr=7e-5,weight_decay=1e-4)
        self.weight = float(settings["style_weight"])
        self.rng = torch.Generator(device=env.device).manual_seed(271039)
        print("STANDING_MOCAP_AMP", [[len(x) for x in s] for s in self.real], [len(x) for x in self.test], flush=True)

    def reset(self, ids):
        self.count[ids] = 0

    def choose(self, pool, length):
        return pool[torch.randint(len(pool),(length,),generator=self.rng,device=self.device)]

    def mirrored(self, windows):
        return self.mirror.amp(windows.reshape(-1,4,self.feature_size)).flatten(1)

    @torch.no_grad()
    def reward(self, masks):
        env = self.env
        x = features(env.q,env.qd,env.poses[:,env.pelvis_id,:3],env.poses[:,env.pelvis_id,3:],
                     env.root_vel,env.poses[:,env.key_ids,:3]).nan_to_num()
        self.history = torch.cat((self.history[:,1:],x[:,None]),dim=1)
        self.count.add_(1).clamp_(max=4)
        history = self.history.flatten(1)
        style = torch.zeros_like(env.q[:,0])
        for stage, mask in enumerate(masks):
            ids = (mask & (self.count>=4)).nonzero(as_tuple=False).flatten()
            if len(ids):
                sample = history[ids]
                pending = self.choose(sample,min(192,len(ids)))
                self.pending[stage].append(pending)
                # Allow the discriminator to see several batches before assigning rewards.
                if self.updates >= 3:
                    value = .5*(self.discriminator(self.normalize(sample))[:,stage]
                                + self.discriminator(self.normalize(self.mirrored(sample)))[:,stage])
                    style[ids] = (1-.25*(value-1).square()).clamp(0.,1.)
                    self.active_frames[stage] += len(ids)
        return self.weight*env.dt*style

    def update(self):
        for phase in range(2):
            if self.pending[phase]:
                fresh = torch.cat(self.pending[phase],0).clone()
                self.n_windows[phase] += len(fresh)
                old = self.replay[phase]
                self.replay[phase] = (fresh if old is None else torch.cat((old,fresh),0))[-24000:]
                self.pending[phase].clear()
        available = [phase for phase in range(2) if self.replay[phase] is not None]
        if not available:
            return {}
        results = []
        for _ in range(6):
            values = []
            for phase in available:
                quiet,step = self.real[phase]
                reference = torch.cat((self.choose(quiet,176),self.choose(step,336)),0)
                real = self.normalize(reference).detach().requires_grad_(True)
                strategy_windows = self.choose(self.replay[phase],512)
                strategy_windows = torch.cat((strategy_windows[:256],self.mirrored(strategy_windows[256:])),0)
                fake = self.normalize(strategy_windows).detach()
                r = self.discriminator(real)[:,phase]
                f = self.discriminator(fake)[:,phase]
                grad = torch.autograd.grad(r.sum(),real,create_graph=True)[0]
                penalty = grad.square().sum(-1).mean()
                adversarial = .5*((r-1).square().mean()+(f+1).square().mean())
                values.append(torch.stack((adversarial + 10*penalty, r.mean(), f.mean())))
            values = torch.stack(values).mean(0)
            self.optimizer.zero_grad()
            values[0].backward()
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(),10.)
            self.optimizer.step()
            results.append(values.detach())
        self.updates += 1
        loss, expert, agent = torch.stack(results).mean(0).cpu().tolist()
        self.stats = dict(mocap_amp_loss=loss, mocap_amp_real_score=expert, mocap_amp_fake_score=agent)
        if self.updates % 10 == 0:
            with torch.no_grad():
                values = [.5*float((self.discriminator(self.normalize(sample))[:,i]
                                    + self.discriminator(self.normalize(self.mirrored(sample)))[:,i]).mean())
                          for i,sample in enumerate(self.test)]
            print("MOCAP_AMP_UPDATE", self.updates, self.stats, "holdout_scores", values,
                  "fake_windows", self.n_windows, "active_reward_frames", self.active_frames.tolist(),flush=True)
        return self.stats

install_clean_retention = retention_anchor.install


def install_retention(runner, env):
    install_clean_retention(runner,env)
    settings = env.cfg["standing_amp_course"]
    if settings["phase"] == "hold":
        return
    replay = settings["replay"]
    observations, actions = [], []
    for path in replay["paths"]:
        with np.load(path) as packet:
            observations.append(packet["observations"])
            actions.append(packet["actions"])
    raw = torch.from_numpy(np.concatenate(observations)).to(env.device)
    target = torch.from_numpy(np.concatenate(actions)).to(env.device)
    if (raw.shape != (len(target),248) or target.shape[1:] != (31,)
            or not (torch.isfinite(raw).all() and torch.isfinite(target).all())):
        raise ValueError("Invalid standing teacher replay")
    update, actor, optimizer = runner.alg.update, runner.alg.actor, runner.alg.optimizer

    def apply_retention():
        losses = update()
        errors = []
        for _ in range(replay["steps"]):
            ids = torch.randint(len(raw),(replay["batch_size"],),device=env.device)
            packet = TensorDict({"policy":raw[ids]},batch_size=[len(ids)])
            mse = (actor(packet)-target[ids]).square().mean()
            optimizer.zero_grad()
            (replay["weight"]*mse).backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
            optimizer.step()
            errors.append(mse.detach())
        losses["standing_teacher_rmse"] = float(torch.stack(errors).mean().sqrt())
        return losses

    runner.alg.update = apply_retention


def install_training_state(runner, env):
    settings = env.cfg["standing_amp_course"]
    source = Path(settings["continuation"])
    saved = torch.load(source,map_location="cpu",weights_only=True)
    initial_amp = saved.get("standing_recovery_amp_state")
    recovery = env.push_recovery
    amp = None
    if settings["phase"] == "amp":
        amp = recovery.amp = StandingRecoveryAMP(env,settings)
        if initial_amp is not None:
            amp.load_state_dict(initial_amp)
            amp.updates = int(saved["standing_recovery_amp_updates"])
            rng_state = saved.get("standing_recovery_amp_rng")
            if rng_state is not None:
                amp.rng.set_state(rng_state)
        elif settings["completed_before"] > 0:
            raise ValueError("AMP continuation is missing its discriminator state")

    original_update, original_save, learn = runner.alg.update, runner.alg.save, runner.learn

    def update():
        losses = original_update()
        if amp is not None:
            losses.update(amp.update())
        return losses

    def save():
        state = original_save()
        if "amp_state" in saved:
            state["amp_state"] = saved["amp_state"]
        if amp is not None:
            state.update(standing_recovery_amp_state=amp.state_dict(),standing_recovery_amp_updates=amp.updates,
                         standing_recovery_amp_rng=amp.rng.get_state())
        return state

    def learn_with_snapshots(iterations, **kwargs):
        stage_start = settings["start_iteration"]
        previous = settings["completed_before"]
        total = settings["iterations"]
        if runner.current_learning_iteration != stage_start+previous+1 or iterations != total-previous:
            raise ValueError("Training iteration does not match the saved curriculum progress")
        for role in ("actor","critic"):
            actual = getattr(runner.alg,role).state_dict()
            expected = saved[f"{role}_state_dict"]
            if actual.keys() != expected.keys() or any(not torch.equal(actual[key].cpu(),t) for key,t in expected.items()):
                raise ValueError(f"Unmatched {role} parameters on continuation")
        trainable = [name for name,param in runner.alg.actor.named_parameters() if param.requires_grad]
        if not trainable or any(not name.startswith("correction.residual.") for name in trainable):
            raise ValueError("Only the standing residual should be trainable")
        runner.alg.optimizer.load_state_dict(saved["optimizer_state_dict"])
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = runner.alg.learning_rate

        folder = Path(runner.logger.log_dir)
        p.write(folder/"resume_verified.json",dict(source=str(source),source_inputs=p.checkpoint_inputs(source),
                completed_before=previous,ppo_optimizer_restored=True,amp_optimizer_restored=initial_amp is not None,
                initial_amp_updates=amp.updates if amp is not None else 0))
        original_log = runner.logger.log

        def log(**status):
            original_log(**status)
            done = status["it"]-stage_start
            if done % settings["save_every"] and done % settings["evaluate_every"] and done != total:
                return
            checkpoint = folder/f"standing_{done:05d}.pt"
            temporary = checkpoint.with_suffix(".pt.tmp")
            torch.save({**save(),"iter":runner.current_learning_iteration,"infos":None},temporary)
            temporary.replace(checkpoint)
            progress = p.read(folder/"status.json")
            p.write(checkpoint.with_suffix(".json"),dict(checkpoint=str(checkpoint),completed=done,
                    checkpoint_inputs=p.checkpoint_inputs(checkpoint),profile_sha256=settings["profile_sha256"],
                    training_seconds=settings["seconds_before"]+progress["elapsed_seconds"]))
            print("STANDING_STAGE_SNAPSHOT",settings["phase"],done,total,checkpoint,flush=True)

        runner.logger.log = log
        return learn(iterations,**kwargs)

    runner.alg.update,runner.alg.save,runner.learn = update,save,learn_with_snapshots


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--worker-lock",type=Path,required=True)
    own,arguments = cli.parse_known_args()
    sys.argv = [sys.argv[0],*arguments]
    anon_standing_push.StandingPushMix = ConstantStandingPush
    anon_push_recovery.PushRecovery = StandingRecovery
    amp_motion_prior.install_amp = install_training_state
    retention_anchor.install = install_retention
    with p.exclusive_run(own.worker_lock):
        runpy.run_path(str(SOURCE/"train_anon_locomotion.py"),run_name="__main__")
