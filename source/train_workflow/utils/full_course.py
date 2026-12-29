"""V5 full-song environment allocation and confirmation clock."""
import math

import torch


class FullPractice:
    """Fixed lanes, not per-reset probabilities: a short lane resets much more often."""
    def __init__(self, duration, dt, device):
        self.frames = max(1, round(duration/dt))
        self.dt = dt
        self.device = device
        self.targets = None
        self.consolidating = False

    def refresh(self, history, consolidating):
        self.consolidating = consolidating
        self.targets = None
        targets = []
        rounds = {}
        # Only use whole-song evidence: clip failures can use local time.
        for record in reversed(history):
            if record.get("kind") != "full":
                continue
            iteration = record["iteration"]
            if iteration not in rounds:
                if len(rounds) == 3:
                    break
                rounds[iteration] = len(rounds)
            for trial in record["results"]:
                times = [f.get("time_s") for f in trial.get("acceptance", {}).get("failures", [])]
                times.append(trial.get("quality", {}).get("first_issue_s"))
                if not trial.get("completed", True):
                    times.append(trial.get("reached_s"))
                # Deduplicate per second, but retain the first actual control time.
                first = {}
                for t in times:
                    if t is not None and math.isfinite(t) and 0 <= t <= self.frames*self.dt:
                        first[int(t)] = min(first.get(int(t), t), t)
                targets.extend(list(first.values()) * (4, 2, 1)[rounds[iteration]])
        if targets:
            self.targets = torch.tensor(targets, device=self.device, dtype=torch.float32)

    def sample(self, ids, full_steps):
        start = torch.zeros_like(ids, dtype=torch.long)
        target = torch.full_like(start, full_steps)
        if self.consolidating or self.frames <= round(8/self.dt):
            return start, target
        lane = ids % 20
        # 15 whole-song, 2 precise, 2 nearby, 1 uniform. Rotate the lane
        # assignment across env IDs only, so a subset reset keeps the same role.
        local = lane >= 15
        length = torch.randint(round(8/self.dt), round(15/self.dt)+1, ids.shape,
                               device=ids.device).clamp_max(self.frames)
        last = self.frames - length
        uniform = (torch.rand(ids.shape, device=ids.device)*(last+1)).long()
        chosen = uniform
        if self.targets is not None:
            seconds = self.targets[torch.randint(len(self.targets), ids.shape, device=ids.device)]
            lead = 2 + torch.rand(ids.shape, device=ids.device)*3
            lead = torch.where(lane < 17, 3., lead)
            near = ((seconds-lead)/self.dt).round().long().clamp_min(0).minimum(last)
            chosen = torch.where(lane == 19, uniform, near)
        return torch.where(local, chosen, start), torch.where(local, length, target)


def full_interval(selector, confirm_interval):
    return min(selector.interval, confirm_interval) if selector.streak else selector.interval


def next_full_check(completed, anchor, selector, confirm_interval):
    """Re-anchor after every formal check, including a failed confirmation."""
    base = max(anchor, selector.last_iteration or 0)
    period = full_interval(selector, confirm_interval)
    return completed + period - (completed-base) % period

