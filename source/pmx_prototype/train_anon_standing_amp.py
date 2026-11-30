"""Train the two fixed standing recovery courses and verify the resulting policy."""

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

import source_layout
from training.push_pipeline import campaign as p
from training.push_pipeline import standing_amp_eval as evaluate


DEFAULTS = dict(
    baseline=p.ROOT/"output/anon_stand3d_20261127/focus12h/stages/focus_02/attempt_01/train/policy_final.pt",
    reference=p.ROOT/"output/anon_standing_amp_70n_20261128/run8192/result.json",
    mocap=p.ROOT/"output/anon_standing_amp_20261128/mocap_30hz/amp_expert.npz",
    recipe=p.CONFIG/"standing_amp_2stage.json", num_envs=p.DEFAULT_TRAIN_ENVS, hold_iterations=1080, amp_iterations=340,
    hold_evaluate_every=p.DEFAULT_ACCEPTANCE_INTERVAL, amp_evaluate_every=p.DEFAULT_ACCEPTANCE_INTERVAL,
    save_every=40, seed=5513, video=True,
)
PATHS = {"baseline","reference","mocap","recipe"}
FLOORS = (58,34)


def resolve_plan(args, folder):
    values = {key:getattr(args,key) for key in DEFAULTS}
    for key in PATHS:
        if values[key] is not None:
            values[key] = str(values[key].resolve())
    if args.resume:
        recorded = p.read(folder/"plan.json")
        conflicts = [key for key,value in values.items() if value is not None and recorded[key] != value]
        if conflicts:
            raise ValueError(f"Resume arguments differ from the saved plan: {', '.join(conflicts)}")
        return recorded
    plan = {key:value if value is not None else (str(DEFAULTS[key]) if key in PATHS else DEFAULTS[key])
            for key,value in values.items()}
    return plan


def validate_inputs(plan):
    baseline = Path(plan["baseline"])
    comparison = Path(plan["reference"])
    mocap = Path(plan["mocap"])
    recipe = Path(plan["recipe"])
    state = p.read(comparison)["candidate"]
    if not state["accepted"] or state["matched_impulse_cases"] != 1696:
        raise ValueError("Use an accepted standing policy report with the original P-key results")
    if p.checkpoint_inputs(Path(state["checkpoint"])) != state["checkpoint_inputs"]:
        raise ValueError("The video and regression reference checkpoint has changed")
    config = p.read(baseline.with_name("env_config.json"))
    verified = p.read(Path(state["checkpoint"]).with_name("env_config.json"))["standing_load_reference"]
    if verified["sha256"] != p.digest(baseline):
        raise ValueError("The original P-key reference must match the selected impulse baseline")
    actor = p.read(baseline.with_name("agent_config.json"))["actor"]
    if (actor["class_name"]!="anon_standing_bridge:StandingBridgeActor"
            or len(actor["recovery"]["standing_fullbody_indices"])!=23):
        raise ValueError("Use the accepted 23-joint standing recovery controller")
    with np.load(mocap) as archive:
        required = {"expert","phase","stepped","holdout","holdout_phase","training_subjects",
                    "holdout_subjects","joint_names","key_names","dt"}
        if not required.issubset(archive.files) or archive["expert"].shape[1:] != (4,96):
            raise ValueError("Use the 30 Hz retargeted human push-recovery feature bank")
        if not math.isclose(float(archive["dt"]), config["decimation"]/config["physics_hz"]):
            raise ValueError("Motion and control sample rates differ")
    fixed = p.read(recipe)
    for phase in ("hold","amp"):
        mix = fixed[phase]
        if set(mix["duration_weights"]) != {"0.55","0.75","1.00","1.25","1.50","1.75","2.00"} or len(mix["azimuth_weights"])!=8:
            raise ValueError(f"{phase} must cover all standing push durations and sectors")
        if any(not math.isfinite(x) or x <= 0 for x in (*mix["duration_weights"].values(),*mix["azimuth_weights"],
                                                        mix["learning_rate"],*(b["weight"] for b in mix["long_force_bands"]))):
            raise ValueError(f"{phase} has non-positive sampler weights or learning rate")
        for limits in [mix["force_bounds_N"],*(b["bounds_N"] for b in mix["long_force_bands"])]:
            if len(limits)!=2 or not 0. < limits[0] <= limits[1] < math.inf:
                raise ValueError(f"Invalid force sampler bounds in {phase}")
    for name in ("num_envs","hold_iterations","amp_iterations","hold_evaluate_every","amp_evaluate_every","save_every"):
        if not isinstance(plan[name],int) or plan[name] < 1:
            raise ValueError(f"Invalid positive integer {name}")
    dependencies = [
        Path(__file__).resolve(), recipe, mocap, comparison, p.SOURCE/"train_anon_locomotion.py", p.TRAINING_DEFAULTS_SOURCE,
        p.WORKERS/"standing_amp_train.py",p.WORKERS/"standing_amp_eval.py",p.WORKERS/"measure.py",p.WORKERS/"trials.py",
        p.SOURCE/"training"/"anon_standing_load.py",p.SOURCE/"training"/"anon_push_recovery.py",
        p.SOURCE/"training"/"anon_standing_push.py",p.SOURCE/"training"/"amp_motion_prior.py",
        Path(config["asset"]),Path(config["full_motion_path"]),*map(Path,config["amp_expert_paths"]),
    ]
    for reference in [*state["pulse"]["batches"].values(),*state["held"]["batches"]["2.00"].values()]:
        dependencies.extend(Path(reference)/name for name in ("protocol.json","trials.csv","telemetry.npz"))
    if plan["video"]:
        from runtime.anon_crowd_recording import find_ffmpeg
        find_ffmpeg()
        dependencies.extend([p.WORKERS/"prepare_and_bake.py",p.WORKERS/"render.py",
                             p.ROOT/"output/pmx_prototype/character.usdc",p.ROOT/"media/anon/Anon Chihaya.pmx"])
    signature = p.checkpoint_inputs(baseline) | state["checkpoint_inputs"]
    signature.update({str(path.resolve()):p.digest(path) for path in dependencies})
    signature["plan"] = plan
    return fixed,state,signature


def draft_profile(root, plan, course, phase, origin, teacher=None):
    settings = {**course["training"],"train_retention_teacher_checkpoint":str(origin)}
    phase_mix = course[phase]
    recovery = {**course["recovery"],"learning_rate":phase_mix["learning_rate"],"release_focus":phase_mix["release_focus"]}
    recovery["spatial"] = {key:phase_mix[key] for key in ("force_bounds_N","duration_weights","azimuth_weights","long_force_bands")}
    settings["train_push_recovery"] = recovery
    baseline = Path(plan["baseline"])
    settings["standing_load_reference"] = dict(checkpoint=str(baseline),sha256=p.digest(baseline))
    settings["standing_amp_course"] = dict(
        phase=phase,iterations=plan[f"{phase}_iterations"],save_every=plan["save_every"],
        evaluate_every=plan[f"{phase}_evaluate_every"],origin=str(origin))
    if phase == "amp":
        if teacher["checkpoint_inputs"] != p.checkpoint_inputs(origin) or p.digest(Path(teacher["path"])) != teacher["sha256"]:
            raise ValueError("The AMP rehearsal must come from the selected physical phase checkpoint")
        settings["standing_amp_course"].update(expert=plan["mocap"],style_weight=phase_mix["style_weight"],
            replay={**phase_mix["replay"],"paths":[teacher["path"]]})
    path = root/f"{phase}_profile.json"
    if path.exists():
        if p.read(path) != settings:
            raise ValueError(f"The saved {phase} course profile differs from the entry recipe")
    else:
        p.write(path,settings)
    return path


def saved_snapshots(parent, profile, total):
    paths = sorted(parent.glob("attempt_*/train/standing_*.json"))
    snapshots = {}
    for path in paths:
        receipt = p.read(path)
        count = receipt["completed"]
        if receipt["profile_sha256"] != profile or not 0<count<=total:
            raise ValueError(f"Snapshot outside the configured course: {path}")
        checkpoint = path.with_suffix(".pt")
        if Path(receipt["checkpoint"]) != checkpoint or receipt["checkpoint_inputs"] != p.checkpoint_inputs(checkpoint):
            raise ValueError(f"Checkpoint snapshot has changed: {checkpoint}")
        snapshots[count] = receipt
    return snapshots


def verify_trained(start, checkpoint, updates, phase):
    a,b = [torch.load(path,map_location="cpu",weights_only=True) for path in (start,checkpoint)]
    if b["iter"]-a["iter"] != updates:
        raise ValueError(f"{phase} did not train the configured number of PPO updates")
    changed = []
    for role in ("actor_state_dict","critic_state_dict"):
        if a[role].keys() != b[role].keys():
            raise ValueError(f"Policy structure changed during {phase}")
        for key,old in a[role].items():
            equal = torch.equal(old,b[role][key])
            if key.startswith("obs_normalizer.") or (role=="actor_state_dict" and not key.startswith("correction.residual.")):
                if not equal:
                    raise ValueError(f"Frozen {role}.{key} changed")
            elif role=="actor_state_dict" and not equal:
                changed.append(key)
    if not changed:
        raise ValueError(f"{phase} did not modify the standing policy")
    if phase=="amp" and not 0 < b.get("standing_recovery_amp_updates",0) <= updates:
        raise ValueError("The human motion discriminator did not update")
    return dict(changed_actor_tensors=changed,amp_updates=b.get("standing_recovery_amp_updates",0))


def train_phase(campaign, plan, course, phase, origin, teacher=None):
    parent = campaign.root/"stages"/f"{phase}_training"
    profile = draft_profile(campaign.root,plan,course,phase,origin,teacher)
    profile_sha = p.digest(profile)
    total = plan[f"{phase}_iterations"]
    origin_iteration = int(torch.load(origin,map_location="cpu",weights_only=True)["iter"])

    def action(work):
        snapshots = saved_snapshots(parent,profile_sha,total)
        before = max(snapshots,default=0)
        start = Path(snapshots[before]["checkpoint"]) if before else origin
        seconds_before = snapshots[before]["training_seconds"] if before else 0.
        if before < total:
            config = p.read(profile)
            config["standing_amp_course"].update(continuation=str(start),start_iteration=origin_iteration,
                completed_before=before,seconds_before=seconds_before,profile_sha256=profile_sha)
            p.write(work/"profile.json",config)
            stage_seed = plan["seed"]+(0 if phase=="hold" else 2000)+before
            print(f"STANDING_TRAIN {phase} {before}/{total} {plan['num_envs']} envs from {start}",flush=True)
            evaluate.run_worker(work,"train",p.WORKERS/"standing_amp_train.py",
                "--worker-lock",campaign.root/"worker_guard","--mode","train","--checkpoint",start,
                "--config-override",work/"profile.json","--run-dir",work/"train","--num-envs",plan["num_envs"],
                "--num-steps-per-env",campaign.rollout_steps,
                "--iterations",total-before,"--seed",stage_seed,"--headless","--no-acceptance-video")
            actual_time = seconds_before + p.read(work/"train"/"training_time.json")["training_seconds"]
            snapshots = saved_snapshots(parent,profile_sha,total)
        else:
            actual_time = seconds_before
        if total not in snapshots:
            raise RuntimeError(f"{phase} stopped at a saved {max(snapshots,default=0)}/{total}. Resume the same output.")
        checkpoint = Path(snapshots[total]["checkpoint"])
        receipt = verify_trained(origin,checkpoint,total,phase)
        p.write(work/"training.json",dict(phase=phase,origin=str(origin),iterations=total,training_seconds=actual_time,
                snapshots=list(snapshots.values()),**receipt))

    work = campaign.stage(f"{phase}_training",action)
    receipt = p.read(work/"training.json")
    if receipt["origin"] != str(origin) or receipt["iterations"] != total:
        raise ValueError(f"Saved {phase} training has incompatible inputs")
    return receipt


def results(report):
    totals = report["held"]["totals"]["2.00"]
    return totals["70"]["recovered"],totals["95"]["recovered"]


def meets_holds(report):
    return all(a>=b for a,b in zip(results(report),FLOORS,strict=True))


def choose_hold_base(reports):
    def rank(report):
        moderate,strong = results(report)
        return (min(moderate,58)/58+min(strong,34)/34, strong,moderate,report["iterations"])
    return max(reports,key=rank)


def choose_final(reports):
    def rank(report):
        moderate,strong = results(report)
        stable = report["held"]["totals"]["2.00"]["95"]["stable_last_second"]
        return (meets_holds(report),min(moderate,58)/58+min(strong,34)/34,strong,moderate,stable,report["iterations"])
    return max(reports,key=rank)


def assess_phase(campaign, plan, training, reference):
    phase = training["phase"]
    interval = plan[f"{phase}_evaluate_every"]
    result = []
    for item in training["snapshots"]:
        count = item["completed"]
        if count%interval and count!=training["iterations"]:
            continue
        checkpoint = Path(item["checkpoint"])
        if item["checkpoint_inputs"] != p.checkpoint_inputs(checkpoint):
            raise ValueError(f"{phase} checkpoint changed before evaluation")

        def measure(work):
            report = evaluate.assess_holds(work,checkpoint,reference)
            report["iterations"] = count
            p.write(work/"holds.json",report)
            print("STANDING_RETEST",phase,count,*results(report),flush=True)

        directory = campaign.stage(f"{phase}_eval_{count:05d}",measure)
        report = p.read(directory/"holds.json")
        if report["checkpoint_inputs"] != item["checkpoint_inputs"]:
            raise ValueError("The phase acceptance record has a different checkpoint")
        result.append(report)
    return result


def run(campaign, plan, course, reference):
    root = campaign.root
    started = time.perf_counter()
    baseline = Path(plan["baseline"])
    hold = train_phase(campaign,plan,course,"hold",baseline)
    hold_results = assess_phase(campaign,plan,hold,reference)
    hold_best = choose_hold_base(hold_results)
    print("STANDING_HOLD_COMPLETED",hold["training_seconds"],hold_best["iterations"],*results(hold_best),flush=True)

    def capture(work):
        p.write(work/"teacher.json",evaluate.capture_teacher(work,Path(hold_best["checkpoint"])))

    teacher_dir = campaign.stage("held_rehearsal",capture)
    teacher = p.read(teacher_dir/"teacher.json")
    amp = train_phase(campaign,plan,course,"amp",Path(hold_best["checkpoint"]),teacher)
    amp_results = assess_phase(campaign,plan,amp,reference)
    candidate = choose_final(amp_results)
    print("STANDING_AMP_COMPLETED",amp["training_seconds"],candidate["iterations"],*results(candidate),flush=True)

    def regression(work):
        p.write(work/"pulse.json",evaluate.verify_impulses(work,Path(candidate["checkpoint"]),reference))

    impulse_dir = campaign.stage("final_pulse",regression)
    pulse = p.read(impulse_dir/"pulse.json")
    if pulse["checkpoint_inputs"] != candidate["checkpoint_inputs"]:
        raise ValueError("P-key regression was measured on a different checkpoint")
    candidate.update(pulse=pulse,matched_impulse_cases=pulse["matched_impulse_cases"],accepted=meets_holds(candidate))
    report_file = root/"result.json"
    result = dict(plan=plan,baseline=str(baseline),reference=reference["checkpoint"],
        hold=dict(training=hold,measurements=hold_results,selected=hold_best),
        amp=dict(training=amp,measurements=amp_results),teacher=teacher,candidate=candidate,video=None)
    if not report_file.exists():
        p.write(report_file,result)
    if plan["video"]:
        def record(work):
            p.write(work/"video.json",dict(path=evaluate.record_video(work,reference,candidate)))
        video_dir = campaign.stage("comparison",record)
        result["video"] = p.read(video_dir/"video.json")["path"]
        proof = p.read(video_dir/"video_validation.json")
        if p.digest(Path(result["video"])) != proof["sha256"] or proof["candidate"] != candidate["checkpoint"]:
            raise ValueError("The published standing comparison video has changed")
    result["elapsed_seconds_this_invocation"] = time.perf_counter()-started
    result["stage_seconds"] = {name:item["seconds"] for name,item in campaign.progress["stages"].items()}
    p.write(report_file,result)
    print("STANDING_COURSE_DONE",candidate["accepted"],*results(candidate),result["video"],flush=True)
    return 0 if candidate["accepted"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","reference","mocap","recipe"):
        parser.add_argument(f"--{key}",type=Path,help=f"Default: {DEFAULTS[key]}")
    for key in ("num_envs","hold_iterations","amp_iterations","hold_evaluate_every","amp_evaluate_every","save_every","seed"):
        parser.add_argument(f"--{key.replace('_','-')}",type=int,help=f"Default: {DEFAULTS[key]}")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--resume",action="store_true",help="Use the plan and last verified checkpoints in this output")
    parser.add_argument("--video",action=argparse.BooleanOptionalAction,default=None,help="Record a paired video by default")
    parser.add_argument("--check",action="store_true",help="Verify the plan, frozen input, and reports without running Kit")
    args = parser.parse_args()
    folder = args.output.resolve()
    plan = resolve_plan(args,folder)
    course,reference,signature = validate_inputs(plan)
    signature.update(p.rollout_signature(folder if args.resume else None))
    if args.check:
        rollout_steps = signature.get("rollout_steps",p.LEGACY_ROLLOUT_STEPS)
        print(dict(plan=plan,rollout_steps=rollout_steps,
                   ppo_mini_batches=p.default_mini_batches(plan["num_envs"],rollout_steps),
                   benchmark=results(reference),pulse_cases=reference["matched_impulse_cases"]),flush=True)
        return 0
    if not args.resume:
        folder.mkdir(parents=True)
        p.write(folder/"plan.json",plan)
        (folder/"worker_guard").mkdir()
    with p.exclusive_run(folder):
        campaign = p.Campaign(folder,signature,args.resume)
        return run(campaign,plan,course,reference)


if __name__ == "__main__":
    sys.exit(main())
