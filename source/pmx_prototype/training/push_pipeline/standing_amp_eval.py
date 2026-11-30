"""Shared matched standing-force acceptance, teacher capture and recording."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE),str(Path(__file__).resolve().parent)]
import source_layout
from training.push_pipeline import campaign as p
from shots import DIRECTION_LABEL
from trials import read_batch, recovery_confirmation


STANDING_FORCES = (45,70,95,125,155)
HOLD_GRIDS = {"fixed":(11.25,.03125,4.1),"offset":(33.75,.09375,4.4)}
TEACHER_GRIDS = ((5.625,.046875,4.23),(28.125,.15625,4.58))
TEACHER_FORCES = (64,70,76,86,95,103)
PULSE_BATCHES = ("fixed","offset","+45","-45","+60","-60")
MATCH_PROTOCOL = (
    "cases","direction_names","levels_m_s","asset","physics_hz","control_dt",
    "force_application_link","force_profile","force_substep_fractions","elevation_degrees",
    "observation_after_push_seconds","gait_phase_samples","angle_offset_degrees",
    "phase_offset_cycles","minimum_onset_seconds","force_duration_seconds","force_levels_newtons",
)
MATCH_TRIAL = ("case","phase_bin","direction","impulse_m_s","onset_seconds","peak_force_N","impulse_Ns")


def run_worker(folder, name, program, *arguments):
    command = [sys.executable,"-u",str(program),*map(str,arguments)]
    log = folder/f"{name}.log"
    with log.open("x",encoding="utf8",buffering=1) as handle:
        print(subprocess.list2cmdline(command),file=handle,flush=True)
        result = subprocess.run(command,cwd=p.ROOT,stdout=handle,stderr=subprocess.STDOUT,
                                env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    if result.returncode:
        raise RuntimeError(f"{program.name} failed ({result.returncode}). Log: {log}")


def hold_arguments(checkpoint, folder, geometry, forces=STANDING_FORCES):
    angle,phase,lead = geometry
    return ("--checkpoint",checkpoint,"--output",folder,"--only","stand","--phases",4,
            "--angle-offset-deg",angle,"--phase-offset",phase,"--lead-seconds",lead,
            "--post-seconds",8,"--foot-loads","--hold-seconds",2,"--force-newtons",*forces)


def loaded_landings(force, speed, dt):
    unloaded, loaded = force < .035, force >= .17
    result = []
    for foot in range(2):
        for f in range(2,len(force)-2):
            if unloaded[f-2:f,foot].all() and loaded[f:f+3,foot].all():
                horizon = speed[f:min(len(speed),f+round(.35/dt))]
                result.append((f,bool(speed[f]-horizon.min()>=.05)))
    return sorted(result)


def hold_outcomes(folder):
    protocol,rows = read_batch(folder)
    dt = protocol["control_dt"]
    duration = protocol["force_duration_seconds"]
    horizon = round(protocol["observation_after_push_seconds"]/dt)
    release = math.ceil(duration/dt-1.e-8)
    tail = round(1./dt)
    with np.load(folder/"telemetry.npz") as traces:
        frames,load,mass,onset = (traces[k] for k in ("frames","foot_load_N","mass","onset"))
        for row in rows:
            i = int(row["trial_id"])
            start = onset[i]+1
            segment = frames[start:start+horizon,i]
            feet = load[start:start+horizon,i]/(9.81*mass[i])
            fall = float(row["fall_seconds"]) if row["fall_seconds"] else None
            timing = None if row["precondition_fell"] or row["fell"] else recovery_confirmation(
                segment[release:,:3],np.zeros(3),dt)
            speed = np.linalg.norm(segment[:,:2],axis=1)
            steps = loaded_landings(feet,speed,dt)
            stable = (timing is not None and speed[-tail:].max()<.10
                      and np.abs(segment[-tail:,2]).max()<.15 and (segment[-tail:,6]<=-.93).all()
                      and np.mean(feet[-tail:].sum(axis=1)>=.65)>=.80
                      and not any(f>=horizon-tail for f,_ in steps))
            row.update(force_N=round(float(row["peak_force_N"])),hold_seconds=duration,
                survived_hold=not row["precondition_fell"] and (fall is None or fall>release*dt+1.e-7),
                recovered_after_release=timing is not None,
                recovery_from_onset_seconds=None if timing is None else timing+release*dt,
                settled_last_second=bool(stable),
                loaded_step_while_pushed=any(f+2<release for f,_ in steps),
                loaded_step_after_release=any(f>=release for f,_ in steps),
                displacement_while_pushed_m=float(np.linalg.norm(segment[release-1,3:5]-frames[start-1,i,3:5])))
    return protocol,rows


def matched_holds(before, after):
    a,x = hold_outcomes(before)
    b,y = hold_outcomes(after)
    if any(a[key] != b[key] for key in MATCH_PROTOCOL):
        raise ValueError("Standing force protocols differ")
    result = list(zip(x,y,strict=True))
    if any(l[key] != r[key] for l,r in result for key in MATCH_TRIAL):
        raise ValueError("Standing force direction, time or strength differs")
    return result


def summary(rows):
    result = {}
    for force in (0,*STANDING_FORCES):
        data = [row for row in rows if row["force_N"] == force]
        recovered = [row for row in data if row["recovered_after_release"]]
        times = [row["recovery_from_onset_seconds"]-row["hold_seconds"] for row in recovered]
        result[str(force)] = dict(total=len(data),recovered=len(recovered),
            survived_hold=sum(row["survived_hold"] for row in data),
            falls=sum(row["fell"] or row["precondition_fell"] for row in data),
            stable_last_second=sum(row["settled_last_second"] for row in data),
            median_recovery_after_release_s=float(np.median(times)) if times else None)
    return result


def assess_holds(folder, checkpoint, reference):
    inputs = p.checkpoint_inputs(checkpoint)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(run_worker,folder,f"hold_{name}",p.WORKERS/"measure.py",
                    *hold_arguments(checkpoint,folder/f"hold_{name}",grid))
                   for name,grid in HOLD_GRIDS.items()]
        for item in pending:
            item.result()
    batches,rows = {},[]
    for name in HOLD_GRIDS:
        current = folder/f"hold_{name}"
        ref = Path(reference["held"]["batches"]["2.00"][name])
        if p.read(current/"protocol.json")["inputs_sha256"] != inputs:
            raise ValueError("Hold acceptance was measured on a different checkpoint")
        batches[name] = str(current)
        rows.extend(new for _,new in matched_holds(ref,current))
    result = summary(rows)
    if any(result[str(force)]["total"] != 64 for force in STANDING_FORCES):
        raise ValueError("Both 32-case panels are required for each force level")
    return dict(checkpoint=str(checkpoint),checkpoint_inputs=inputs,
                held=dict(batches={"2.00":batches},totals={"2.00":result}))


def verify_impulses(folder, checkpoint, reference):
    protocols = {key:p.read(Path(reference["pulse"]["batches"][key])/"protocol.json")
                 for key in PULSE_BATCHES}
    if any(record["force_profile"] != "impulse" for record in protocols.values()):
        raise ValueError("The P-key baseline must use single impulses")
    inputs = p.checkpoint_inputs(checkpoint)
    paths = {key:folder/f"pulse_{key}" for key in protocols}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        for key,protocol in protocols.items():
            target = paths[key]
            args = ("--checkpoint",checkpoint,"--output",target,"--only","stand",
                    "--levels",*protocol["levels_m_s"],"--phases",protocol["gait_phase_samples"],
                    "--angle-offset-deg",protocol["angle_offset_degrees"],
                    "--phase-offset",protocol["phase_offset_cycles"],"--lead-seconds",protocol["minimum_onset_seconds"],
                    "--post-seconds",protocol["observation_after_push_seconds"],"--elevation-deg",protocol["elevation_degrees"])
            pending.append(pool.submit(run_worker,folder,target.name,p.WORKERS/"measure.py",*args))
        for task in pending:
            task.result()
    count = 0
    for key,new in paths.items():
        old = Path(reference["pulse"]["batches"][key])
        before,after = [p.read(path/"protocol.json") for path in (old,new)]
        protocol_fields = tuple(field for field in MATCH_PROTOCOL
                                if field not in {"force_duration_seconds","force_levels_newtons"})
        if after["inputs_sha256"] != inputs or any(before[field] != after[field] for field in protocol_fields):
            raise ValueError(f"Unmatched P-key test settings in {key}")
        with np.load(old/"telemetry.npz") as a,np.load(new/"telemetry.npz") as b:
            for name in ("frames","onset","first_fall","commands"):
                np.testing.assert_array_equal(a[name],b[name])
            if (b["hold_blend"] != 0.).any():
                raise ValueError(f"The sustained-force branch was engaged during P-key test {key}")
            count += len(a["onset"])
    if count != 1696:
        raise ValueError(f"Expected 1696 P-key cases, got {count}")
    return dict(batches={k:str(v) for k,v in paths.items()},matched_impulse_cases=count,
                checkpoint_inputs=inputs)


def capture_teacher(folder, checkpoint):
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(run_worker,folder,f"teacher_{i}",Path(__file__).resolve(),"capture",
                    *hold_arguments(checkpoint,folder/f"teacher_{i}",grid,TEACHER_FORCES))
                   for i,grid in enumerate(TEACHER_GRIDS)]
        for item in pending:
            item.result()
    packets = {"70":[],"95":[]}
    totals = {"70":0,"95":0}
    inputs = p.checkpoint_inputs(checkpoint)
    for i in range(len(TEACHER_GRIDS)):
        directory = folder/f"teacher_{i}"
        protocol,rows = hold_outcomes(directory)
        if protocol["inputs_sha256"] != inputs:
            raise ValueError("Teacher samples came from a different checkpoint")
        with np.load(directory/"telemetry.npz") as trace:
            ids = trace["teacher_ids"]
            for band,forces in (("70",(64,70,76)),("95",(86,95,103))):
                success = np.array([r["force_N"] in forces and r["recovered_after_release"] for r in rows])
                totals[band] += int(success.sum())
                mask = success[ids]
                if mask.any():
                    packets[band].append((trace["teacher_obs"][mask],trace["teacher_actions"][mask]))
    rng = np.random.default_rng(783)
    available = {band:tuple(np.concatenate(values) for values in zip(*packets[band],strict=True))
                 for band in packets if packets[band]}
    if not available:
        raise ValueError("The physical phase did not supply successful standing demonstrations")
    size = max(len(obs) for obs,_ in available.values())
    samples = []
    for obs,actions in available.values():
        selected = rng.choice(len(obs),size=size,replace=len(obs)<size)
        samples.append((obs[selected],actions[selected]))
    observations,actions = [np.concatenate(a) for a in zip(*samples,strict=True)]
    file = folder/"teacher.npz"
    np.savez_compressed(file,observations=observations,actions=actions)
    return dict(path=str(file),sha256=p.digest(file),checkpoint_inputs=inputs,
                successful_trials=totals,samples=len(observations))


def worker_capture(arguments):
    import measure
    original = measure.run_trials

    def collect(env, infer, entries, phases, group, np, torch, options):
        class Capture:
            def __init__(self):
                self.frames = []

            def schedule(self, phase, angle):
                return phase,angle

            def begin(self, ids, direction):
                pass

            def action(self, frame, onset, observation, action):
                if frame%2 == 0:
                    age = frame-onset
                    chosen = ((onset>=0) & (age>=round(.34/env.dt)) & (age<=round(3.6/env.dt))).nonzero().flatten()
                    if len(chosen):
                        self.frames.append((chosen,observation["policy"][chosen].clone(),action[chosen].clone()))
                return action

        capture = options.action_experiment = Capture()
        protocol,rows,trace = original(env,infer,entries,phases,group,np,torch,options)
        ids,obs,actions = [torch.cat(a).cpu().numpy() for a in zip(*capture.frames,strict=True)]
        trace.update(teacher_ids=ids,teacher_obs=obs,teacher_actions=actions)
        return protocol,rows,trace

    measure.run_trials = collect
    sys.argv = [sys.argv[0],*arguments]
    measure.main()


def record_video(folder, reference, candidate):
    before,after = [Path(record["held"]["batches"]["2.00"]["fixed"]) for record in (reference,candidate)]
    pairs = matched_holds(before,after)
    choices = []
    for force,count in ((70,2),(95,3)):
        eligible = [(a,b) for a,b in pairs if a["force_N"]==force and not (a["precondition_fell"] or b["precondition_fell"])]
        for position in range(count):
            headings = {a["direction"] for a,_ in choices}

            def priority(pair):
                a,b = pair
                if position == 0:
                    preference = (b["recovered_after_release"],not a["recovered_after_release"],a["survived_hold"])
                elif force == 95 and position == 2:
                    preference = (b["fell"],a["fell"],b["survived_hold"])
                else:
                    preference = (a["recovered_after_release"] and b["recovered_after_release"],
                                  a["direction"] not in headings,b["loaded_step_after_release"])
                return (*preference,-int(a["trial_id"]))

            selected = max(eligible,key=priority)
            eligible.remove(selected)
            choices.append(selected)
    choices.sort(key=lambda pair:int(pair[0]["trial_id"]))
    ids = [int(a["trial_id"]) for a,_ in choices]
    shots = [dict(trial_id=int(a["trial_id"]),title=f'站立 · {a["force_N"]} N × 2 秒',
                direction_cn=DIRECTION_LABEL[a["direction"]],impulse_m_s=a["impulse_m_s"],
                expected_recovery=[a["recovered"],b["recovered"]]) for a,b in choices]
    p.write(folder/"video_plan.json",dict(chosen=candidate["checkpoint"],clean_passed=candidate["accepted"],
            shots=shots,base_label="当前验收版",candidate_label="两段课程"))
    lanes = ("base","trained")
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        for lane,ref,report in zip(lanes,(before,after),(reference,candidate),strict=True):
            args = hold_arguments(report["checkpoint"],folder/lane,HOLD_GRIDS["fixed"])
            pending.append(pool.submit(run_worker,folder,lane,p.WORKERS/"measure.py",
                                       *args,"--match-reference",ref,"--trial-ids",*ids))
        for job in pending:
            job.result()
    with np.load(folder/"base"/"poses.npz") as a,np.load(folder/"trained"/"poses.npz") as b:
        for key in ("trial_ids","dt","onset","commands"):
            np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_allclose(a["force_direction_xy"],b["force_direction_xy"],atol=.001,rtol=0.)
    run_worker(folder,"bake",Path(__file__).resolve(),"bake","--work-dir",folder)
    chapters = p.read(folder/"chapters.json")
    for chapter,(a,b) in zip(chapters,choices,strict=True):
        if chapter["trial_id"] != int(a["trial_id"]):
            raise ValueError("Baked standing retests lost their paired order")
        chapter["force_duration_seconds"] = 2.
        for lane,record in zip(lanes,(a,b),strict=True):
            chapter["lanes"][lane].update(recovered=record["recovered_after_release"],
                                          recovery_seconds=record["recovery_from_onset_seconds"])
    p.write(folder/"chapters.json",chapters)
    output = folder/"acceptance.mp4"
    for attempt in (1,2):
        try:
            run_worker(folder,f"render_{attempt}",p.WORKERS/"render.py","--work-dir",folder,"--destination",output)
            break
        except RuntimeError:
            if attempt==2:
                raise
            for name in ("base_panel.mp4","trained_panel.mp4","acceptance.mp4"):
                path = folder/name
                if path.exists():
                    path.rename(folder/f"incomplete_{name}")
    receipt = p.read(folder/"video_validation.json")
    if receipt["sha256"] != p.digest(output) or receipt["frames"] != 1425 or receipt["candidate"] != candidate["checkpoint"]:
        raise ValueError("Video does not match the accepted policy and paired protocol")
    return str(output)


if __name__ == "__main__":
    command,*flags = sys.argv[1:]
    if command == "capture":
        worker_capture(flags)
    elif command == "bake":
        import prepare_and_bake
        prepare_and_bake.AFTER = 8*prepare_and_bake.FPS
        sys.argv = [sys.argv[0],*flags]
        prepare_and_bake.main()
    else:
        raise SystemExit(f"Unknown internal evaluation worker {command}")
