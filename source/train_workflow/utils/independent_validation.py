"""Full-song inference in a separate Isaac process. The trainer alone awards passes."""
from pathlib import Path
import json
import subprocess
import sys
import time

import torch


def run_worker(runner, wrapped, cfg, report, log_dir, args, infos):
    from .auto_jump_training import AutoJumpController
    from .deployment import atomic_write_json
    from .quality_selection import resolve_profile
    from .validation_recording import save_validation_scene
    from source.my_task.motion_reference import get_or_create_motion_buffer

    out = Path(log_dir)
    report["curriculum_mode"] = "adaptive"
    controller = AutoJumpController(wrapped.unwrapped, report, out)
    wrapped.unwrapped._auto_jump_controller = controller
    state = infos["auto_curriculum"]
    controller.load_state_dict(state)
    controller.quality_profile = resolve_profile(report, args.auto_quality_profile)
    controller.configure(1.)
    controller.record_validation = args.auto_validation_record
    controller.validation_source = "independent_full_validation"
    if controller.record_validation:
        action = cfg.actions.joint_pos
        buf = get_or_create_motion_buffer(wrapped.unwrapped, action.motion_h5_path, action.motion_window_seconds)
        controller.validation_scene = save_validation_scene(out/"validation_media/scene.pt",
            env_cfg=cfg, reference=buf.export_reference(), task=args.task, report=report,
            reference_video=getattr(args, "validation_reference", None))
    seeds = list(range(args.seed, args.seed+3))
    records = controller.validate_seeds(runner, wrapped, seeds)
    atomic_write_json(out/"full_result.json", dict(
        iteration=int(runner.current_learning_iteration)+1, reference=report["source_sha256"],
        robot=report["robot_variant"], hz=report["control_hz"], duration=report["episode_duration_s"],
        profile=controller.quality_profile, envs=wrapped.unwrapped.num_envs, records=records))


def worker_command(args, h5, checkpoint, profile, out):
    entry = Path(__file__).resolve().parents[1]/"g1_vmd_1_train.py"
    cmd = [sys.executable, "-u", str(entry), "--headless", "--resume", "--checkpoint", str(checkpoint),
           "--auto_quality_profile", str(profile), "--motion_h5", str(h5),
           "--validation_only_dir", str(out), "--num_envs", str(args.full_validation_envs),
           "--no_auto_validation_video"]
    for key in ("task", "robot", "dance", "window_frames", "physics_hz", "decimation",
                "episode_full_hold_seconds", "device", "seed", "pd_profile", "auto_jump_review",
                "residual_alpha", "validation_reference_video", "validation_reference_start_seconds",
                "validation_reference_config"):
        value = getattr(args, key, None)
        if value is not None:
            cmd.extend(["--"+key, str(value)])
    for key in ("full_neck_reference", "auto_motion_feedback", "turn_smoothing", "no_validation_reference_video"):
        if getattr(args, key, False):
            cmd.append("--"+key)
    for key in ("self_collisions", "use_reference_residual"):
        value = getattr(args, key, None)
        if value is not None:
            cmd.append(("--" if value else "--no_")+key)
    if not args.auto_validation_record:
        cmd.append("--no_auto_validation_record")
    return cmd


def compatible(inline, small):
    """Calibration guard only. Neither the gate nor its numerical limits change."""
    from .quality_selection import QualitySelection
    if len(inline) != 3 or len(small) != 3:
        return False
    if any(r.get("motion_feedback_required") for r in inline):
        if any(QualitySelection.motion_score(batch) is None for batch in (inline, small)):
            return False
    for a, b in zip(inline, small):
        if any(a[k] != b[k] for k in ("seed", "completed", "quality_passed", "acceptance_passed")):
            return False
        x, y = a["results"][0], b["results"][0]
        if not abs(x["reached_s"] - y["reached_s"]) <= .1:
            return False
        ax, ay = x["acceptance"], y["acceptance"]
        if [e["check"] for e in ax["failures"]] != [e["check"] for e in ay["failures"]]:
            return False
        for key, delta in (("leg_p95", .025), ("height_p95", .01), ("tilt_p95", .025),
                           ("swing_error_p95_m", .01), ("swing_early_contact_s", .1)):
            u, v = ax["metrics"].get(key), ay["metrics"].get(key)
            if u is None or v is None or not abs(u-v) <= delta:
                return False
    return True


def read_worker(out, iteration, controller, seeds, num_envs):
    data = json.loads((out/"full_result.json").read_text(encoding="utf-8"))
    report = controller.report
    expected = dict(iteration=iteration, reference=report["source_sha256"], profile=controller.quality_profile,
                    duration=report["episode_duration_s"], hz=report["control_hz"],
                    robot=report["robot_variant"], envs=num_envs)
    if any(data[k] != v for k, v in expected.items()):
        raise ValueError("Validation configuration differs from the training run")
    records = data["records"]
    if [r["seed"] for r in records] != list(seeds):
        raise ValueError("Incomplete validation seed batch")
    for r in records:
        t, = r["results"]
        if (r["iteration"] != iteration-1 or r["kind"] != "full" or r["tested"] != 1
                or t["start_s"] != 0 or r["validation_protocol"] != "parallel-seed-streams-v1"
                or r["acceptance_scope"] != "continuous_motion"
                or r["completed"] != int(t["completed"])
                or r["quality_passed"] != (t["completed"] and t["quality"]["passed"])
                or r["acceptance_passed"] != (r["quality_passed"] and t["acceptance"]["passed"])
                or bool(r.get("motion_feedback_required")) != (controller.motion_feedback is not None)):
            raise ValueError("Invalid full-song receipt")
        if controller.record_validation and (not Path(t["pose_recording"]).is_file()
                or not Path(t["pose_recording"]).resolve().is_relative_to(out.resolve())):
            raise ValueError("Missing validation recording")
        if r["acceptance_passed"]:
            from .quality_selection import QualitySelection
            if not QualitySelection.passed([r]) or (controller.motion_feedback is not None
                    and QualitySelection.motion_score([r]) is None):
                raise ValueError("Missing independent validation metrics")
        r["validation_envs"] = num_envs
    return records


def publish_worker(controller, records, out, iteration, progress):
    from .deployment import atomic_copy_file
    # Keep the worker scene in place (its path is in the recording metadata).
    for dirname in ("validation_media", "motion_diagnostics"):
        folder = out/dirname/f"iter_{iteration:06d}"
        for source in folder.rglob("*"):
            if source.is_file():
                target = controller.log_dir/source.relative_to(out)
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_copy_file(source, target)
    for record in records:
        trial = record["results"][0]
        if "pose_recording" in trial:
            trial["pose_recording"] = str(controller.log_dir/Path(trial["pose_recording"]).relative_to(out))
        controller.history.append(record)
        progress.validation_finished(record)
    controller.update_validation_difficulty(records, controller.quality_profile)
    controller._render_validations(records, progress)


def validate_full(controller, runner, wrapped, seeds, args, progress, iteration):
    """A failed process is never a failed seed or an accepted policy."""
    from .deployment import atomic_write_json
    backend = args.full_validation_backend
    state = controller.validation_backend_state
    def inline():
        return controller.validate_seeds(runner, wrapped, seeds)

    if backend == "inline" or wrapped.unwrapped.num_envs <= args.full_validation_envs:
        return inline()
    signature = [wrapped.unwrapped.num_envs, *worker_command(args, "", "", "", "")]
    if state.get("signature") != signature:
        state.clear()
        state["signature"] = signature
    if backend == "auto" and state.get("status") == "mismatch":
        return inline()
    device = torch.device(controller.device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(device)[0] // (1024**2)
        if free < 6144:
            progress.emit(f"[独立验收] 空闲显存 {free} MiB，保留原场景验收")
            return inline()

    import tempfile
    root = controller.log_dir.resolve()
    out = Path(tempfile.mkdtemp(prefix=f"independent_{iteration:06d}_", dir=root))
    checkpoint = root/f"model_{iteration-1}.pt"
    progress.status("full_validation", f"独立全曲验收 {iteration} 轮 | {args.full_validation_envs} 环境")
    calibrating = backend == "compare" or state.get("status") != "verified"
    if calibrating:
        progress.begin_overhead("full")
    else:
        progress.validation_started("full", seeds, len(seeds), controller.report["episode_duration_s"])
    started = time.monotonic()
    try:
        runner.save(str(checkpoint))
        cmd = worker_command(args, controller.env.cfg.actions.joint_pos.motion_h5_path,
                             checkpoint, root/"quality_profile.json", out)
        with (out/"worker.log").open("wb") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                           timeout=max(600, int(controller.report["episode_duration_s"]*12)))
        records = read_worker(out, iteration, controller, seeds, args.full_validation_envs)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        progress.end_overhead("full")
        progress.emit(f"[独立验收] {exc}，回退原场景，详见 {out}")
        return inline()
    elapsed = time.monotonic()-started
    if calibrating:
        progress.end_overhead("full")
        original = inline()
        match = compatible(original, records)
        state.update(status="verified" if match else "mismatch", iteration=iteration,
                     envs=args.full_validation_envs, seconds=elapsed)
        atomic_write_json(out/"comparison.json", state)
        progress.emit(f"[独立验收] 耗时 {elapsed:.1f}s | 对照 {state['status']}，本次采用原场景结果")
        return original
    publish_worker(controller, records, out, iteration, progress)
    return records
