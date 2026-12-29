"""One deterministic IRIS OUT episode. Never loads or creates an optimizer."""
import sys
sys.dont_write_bytecode = True
import argparse
from datetime import datetime
import json
from pathlib import Path
from environment import ParallelIris, OUTPUT, LIMIT, BASE_SHA, H5_SHA, torch, np, adapter
from residual import Residual


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--residual", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    env = ParallelIris(1,1)
    try:
        net = Residual(env.obs.size(1)).eval()
        if args.residual:
            ck = torch.load(args.residual, map_location="cpu", weights_only=True)
            cfg = ck["config"]
            if cfg.get("backend"):
                raise ValueError("PhysX checkpoints require train.py --validate-only")
            if (cfg["base_sha256"],cfg["h5_sha256"],cfg["limit_rad"]) != (BASE_SHA,H5_SHA,LIMIT):
                raise ValueError("Checkpoint does not match base, motion or action bounds")
            net.load_state_dict(ck["residual"],strict=True)
        poses = [env.data[0].qpos.copy()]
        for step in range(1,env.last+1):
            _, _, done, info = env.step(net(env.obs)[0].mean)
            if done.item():
                poses.append(info["final_qpos"][0])
                break
            poses.append(env.data[0].qpos.copy())
        x = np.stack(poses)[:,[0,1,2,4,5,6,3]+list(range(7,36))]
        # Match the previous 30 Hz, post-step XY metric including the two-second hold.
        target = np.arange(1,int(np.floor(step*30/50))+1)/30
        times = np.arange(step+1)/50
        xy = np.stack([np.interp(target,times,c) for c in x[:,:2].T],axis=1)
        ref = env.reference30
        error = np.linalg.norm(xy-ref[1:len(target)+1,:2],axis=1)*100
        passed = not info["failed"].item() and step==env.last
        result = dict(completed=passed,steps=step,base_sha256=BASE_SHA,h5_sha256=H5_SHA,
                      residual_sha256=adapter.sha256(args.residual) if args.residual else None,
                      xy_p95_cm=float(np.percentile(error,95)) if passed else None,
                      xy_6s_cm=float(error[179]) if len(error)>=180 else None,
                      pose_order="XYZ XYZW G1 SDK 29",fps=50,updates=0)
        folder = OUTPUT/"evaluation"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True,exist_ok=False)
        np.save(folder/"poses.npy",x)
        (folder/"result.json").write_text(json.dumps(result,indent=2))
        print(folder,result)
    finally:
        env.close()


if __name__ == "__main__":
    main()

