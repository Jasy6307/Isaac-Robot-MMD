"""CPU contract checks only. No Kit, simulator, optimizer or GPU."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import runpy
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace as NS
from unittest.mock import patch, MagicMock

import torch
from official_base import verify_inputs, load_base, ROOT, LIMIT, H5
from physx_env import configure_actions, joint_maps, targets, update_history, PhysxIris
from train import options
from residual import Residual


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    verify_inputs()
    for argv in ([], ["--start-training"], ["--start-training", "--iterations", "0"],
                 ["--validate-only", "--iterations", "1"], ["--validate-only", "--device", "cpu"],
                 ["--start-training", "--validate-only"]):
        with redirect_stderr(StringIO()):
            try:
                options(argv)
            except SystemExit as ex:
                assert ex.code == 2
            else:
                raise AssertionError(argv)
    assert options(["--validate-only"]).envs == 3
    assert options(["--start-training", "--iterations", "1"]).envs == 12288
    assert "isaaclab" not in sys.modules
    action = NS(reference_only_joint_name_expr=["neck"])
    configure_actions(NS(actions=NS(joint_pos=action)))
    assert action.reference_only_joint_name_expr == ["neck"]
    assert not (action.use_reference_residual or action.use_default_offset or action.track_root_reference)
    assert (action.scale, action.offset, action.clip) == (1., 0., None)
    # Only the unused G1_CFG constructors in official robot.py need Lab.
    sys.path.insert(0, str(ROOT))
    modules = {name: MagicMock() for name in ("isaaclab", "isaaclab.sim",
               "isaaclab.actuators", "isaaclab.assets")}
    with patch.dict(sys.modules, modules):
        pi, mdp, names, scale, k, h, width = load_base("cpu")
        assert width == 99 and not pi.training and not any(p.requires_grad for p in pi.parameters())
        read, write = joint_maps(names, ["neck"] + names[::-1], names[::-1])
        assert read == list(range(29, 0, -1))
        try:
            joint_maps(names, names, names[:-1] + ["neck"])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid action accepted")
        m = mdp.motion
        from source.train_workflow.utils.playback.baseline import (
            playback_baseline, G1_TPOSE_ROOT_POS, G1_TPOSE_ROOT_QUAT_XYZW)
        # Load the standalone reference class without task registration.
        buffer_type = runpy.run_path(str(ROOT / "source/my_task/motion_reference/motion_buffer.py"))[
            "DanceMotionReferenceBuffer"]
        buf = buffer_type(str(H5), names, playback_baseline(names), 50., 15.5, "cpu")
        anchor = torch.tensor((*G1_TPOSE_ROOT_POS, *G1_TPOSE_ROOT_QUAT_XYZW))
        PhysxIris.check_reference(NS(mdp=mdp, device="cpu", read=slice(None)), buf, anchor)
        print("PASS: V5 and official references including hold, 876 samples")
        f = torch.tensor([0, 774, 875])
        state = tuple(t[f] for t in (m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd))
        o = mdp.obs(state, torch.zeros(3,29), torch.zeros(3,33), f)
        hist = update_history(torch.ones(3,h,width), o, torch.tensor([True, False, True]))
        assert torch.equal(hist[0,0], o[0]) and torch.all(hist[1,0] == 1)
        base = pi(hist, m.goal(f,k))
        assert torch.isfinite(base).all() and base.shape == (3,29)
        latent = Residual(167)(torch.zeros(3,167))[0].mean
        cmd, applied, delta = targets(mdp.default_q, scale, base, latent, write)
        assert torch.equal(applied, base) and not delta.any()
        torch.testing.assert_close(cmd.flip(1), mdp.default_q + scale*base)
        # Fake mixed termination and time-out in the same vector step.
        raw = NS(step_dt=.02, _r1_xy=torch.tensor([.4,.3,.2]),
                 step=lambda cmd: (None, torch.ones(3), torch.tensor([True,False,False]),
                                   torch.tensor([False,True,False]), {}))
        stub = NS(raw=raw, mdp=mdp, scale=scale, base=base, write=write,
                  delta=delta, observe=lambda mask: mask)
        mask, reward, done, info = PhysxIris.step(stub, torch.full_like(latent, 100.))
        assert mask.tolist() == [True,True,False] and torch.equal(mask, done)
        assert not stub.prev[:2].any() and not stub.delta[:2].any()
        assert (stub.delta[2] == LIMIT).all() and torch.all(reward < 1.)
        assert torch.equal(info["xy_m"], raw._r1_xy)
    assert not torch.cuda.is_initialized()
    print("PASS: CLI, input hashes, IRIS/seed0 CPU forward, joint ordering, limits, mixed resets")


if __name__ == "__main__":
    main()

