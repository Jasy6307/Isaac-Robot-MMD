"""Training-only start distribution for long dance clips."""
from collections import Counter

import torch


def repeated_frames(history, hz, last):
    """Count a failed frame once per validation, aging out recovered starts."""
    counts = Counter()
    rounds = 0
    for record in reversed(history):
        if record.get("stage") != "long" or record.get("kind") != "coverage":
            continue
        failed = {round(row["start_s"] * hz) for row in record["results"]
                  if not row["completed"]}
        counts.update(failed)
        rounds += 1
        if rounds == 4:
            break
    return sorted(i for i, n in counts.items() if n >= 2 and 0 <= i <= last)


class LongStartSampler:
    def __init__(self):
        self.key = None

    def sample(self, baseline, history, hz, max_start):
        last = round(max_start * hz)
        key = (len(history), hz, last, baseline.device)
        if self.key != key:
            frames = repeated_frames(history, hz, last)
            self.targets = torch.tensor(frames, device=baseline.device, dtype=torch.long)
            self.key = key
            print(f"[LONG SAMPLING] base=70% uniform={15 if frames else 30}% "
                  f"exact={10 if frames else 0}% nearby={5 if frames else 0}% "
                  f"target_frames={frames}", flush=True)
        device, shape = baseline.device, baseline.shape
        draw = torch.rand(shape, device=device)
        extra = torch.randint(last + 1, shape, device=device)
        if self.targets.numel():
            exact = self.targets[torch.randint(self.targets.numel(), shape, device=device)]
            radius = max(1, round(.1 * hz))
            offset = torch.randint(-radius, radius, shape, device=device)
            offset = offset + (offset >= 0).long()
            nearby = (exact + offset).clamp(0, last)
            extra = torch.where(draw < .05, nearby, torch.where(draw < .15, exact, extra))
        return torch.where(draw < .30, extra / hz, baseline)
