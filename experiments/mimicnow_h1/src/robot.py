"""Use manifest order for controls, never assume a simulator DOF order."""
import json
from .spec import BASE, N


def load():
    data = json.loads((BASE / "configs/anon_v4.json").read_text(encoding="utf8"))
    if data["schema"] != "anon-h1-v1" or len(data["joints"]) != N:
        raise ValueError("Unexpected H1 rig")
    return data


def index_maps(data, runtime_names):
    names = [j["name"] for j in data["joints"]]
    runtime = list(runtime_names)
    if len(set(runtime)) != len(runtime) or set(runtime) != set(names):
        raise ValueError("Missing, extra or duplicate simulator axes")
    return [runtime.index(n) for n in names], [names.index(n) for n in runtime]
