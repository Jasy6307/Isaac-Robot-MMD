"""Shared PPO rollout defaults for Anon and G1 training."""

DEFAULT_TRAIN_ENVS = 24_576
DEFAULT_ROLLOUT_STEPS = 24
DEFAULT_ACCEPTANCE_INTERVAL = 500
REFERENCE_MINI_BATCHES = 4
REFERENCE_MINI_BATCH_SAMPLES = 98_304
DEFAULT_MINI_BATCHES = DEFAULT_TRAIN_ENVS * DEFAULT_ROLLOUT_STEPS // REFERENCE_MINI_BATCH_SAMPLES

G1_DANCE_TRAIN_ENVS = 12_288
G1_DANCE_ROLLOUT_STEPS = 40
G1_DANCE_MINI_BATCHES = 8
G1_DANCE_SAVE_INTERVAL = 125


def default_mini_batches(num_envs, rollout_steps, *, fallback=REFERENCE_MINI_BATCHES):
    """Keep the reference mini-batch size on compatible rollout sizes."""
    if (num_envs, rollout_steps) == (DEFAULT_TRAIN_ENVS, DEFAULT_ROLLOUT_STEPS):
        return DEFAULT_MINI_BATCHES
    samples = num_envs * rollout_steps
    batches, remainder = divmod(samples, REFERENCE_MINI_BATCH_SAMPLES)
    return max(fallback, batches) if remainder == 0 else min(fallback, samples)
