"""Compare saved stage B rollouts from two freshly verified processes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUTPUT = BASE.parents[1]/"output/mimicnow_h1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, n):
    result = json.loads((path/"result.json").read_text(encoding="utf8"))
    require(result["envs"]==n and "clamped_axes" in result, "missing final gates")
    if n>1:
        require("overlap_velocity_delta" in result,"missing isolation check")
    for name,digest in result["files"].items():
        require(sha256((BASE/name).read_bytes()).hexdigest()==digest,name)
    with np.load(path/"transitions.npz") as data:
        require(data["s"].shape==(result["transitions"]//n,n,75),"state shape")
        require(data["contact"].shape==(*data["s"].shape[:2],4,2,3),"contact shape")
        require(all(np.isfinite(data[key]).all() for key in data.files),"nonfinite")
        same = np.diff(data["episode"],axis=0)==0
        require(not (data["done"][:-1]&same).any(),"continued after termination")
        require((np.diff(data["f"],axis=0)[same]==1).all(),"frame gap")
        require((data["f"][1:][~same]==0).all(),"stale frame index")
        np.testing.assert_allclose(data["s1"][:-1][same],data["s"][1:][same],atol=1e-6)
        np.testing.assert_array_equal(data["a"][:-1][same],data["a_prev"][1:][same])
        require(not data["a_prev"][1:][~same].any(),"stale history")
        require((data["done"]==(data["term"]|data["timeout"]|data["clip_end"])).all(),"terminal masks")
        for k in ("term","timeout","clip_end"):
            require(data[k].any(),k)
    with np.load(path/"stand.npz") as stand:
        require(stand["states"].shape==(60,n,75),"stand duration")
        return result,stand["states"],stand["forces"]


def compare(single,batch):
    s,x,f = read(single,1)
    b,y,g = read(batch,4)
    require(s["inputs"]==b["inputs"] and s["files"]==b["files"],"mixed versions")
    deltas = dict(root_max_m=float(np.linalg.norm(x[...,:3]-y[...,:3],axis=-1).max()),
                  joint_max_rad=float(np.abs(x[...,13:44]-y[...,13:44]).max()),
                  mean_load_max_N=float(np.abs((f-g)[10:,:,:,:,2].mean((0,2))).max()))
    require(deltas["root_max_m"]<.001 and deltas["joint_max_rad"]<.005 and
            deltas["mean_load_max_N"]<5,"stand mismatch")
    return dict(passed=True,single=single.name,batch=batch.name,
                samples=s["transitions"]+b["transitions"],**deltas)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("single")
    parser.add_argument("batch")
    args = parser.parse_args()
    print(json.dumps(compare(OUTPUT/args.single,OUTPUT/args.batch),indent=2))
