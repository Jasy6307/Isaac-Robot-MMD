import torch
from .fusion import FusionActor


def load_fusion(path, device):
    """Restore an inference-only F1 checkpoint, including its preview settings."""
    from .lower_policy import ExtendedActor
    from .lower_train import version
    from pathlib import Path
    from hashlib import sha256

    saved = torch.load(path, weights_only=True, map_location=device)
    if saved["signature"] != version():
        raise ValueError("Incompatible base or asset signature")
    if saved["fusion"] != sha256(Path(__file__).with_name("fusion.py").read_bytes()).hexdigest():
        raise ValueError("Fusion implementation mismatch")
    policy = FusionActor(ExtendedActor(), saved["lookahead"], saved["lateral_gain"])
    policy.load_state_dict(saved["actor"])
    return policy.to(device).eval().requires_grad_(False)
