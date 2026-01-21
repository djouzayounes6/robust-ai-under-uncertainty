"""Benchmark robustness under missing, delayed and noisy observations."""
import numpy as np

from src.filter import RobustFilter
from src.robust import RobustPolicy


def run_trial(missing_rate=0.2, delay=0, noise=0.5, steps=100):
    filter_ = RobustFilter(observation_noise=noise)
    filter_.reset([0.0])
    policy = RobustPolicy()
    errors = []
    for step in range(steps):
        truth = np.array([np.sin(step / 10)], dtype="float32")
        observed = truth + np.random.normal(0, noise, size=1).astype("float32")
        mask = np.random.rand(1) > missing_rate
        filter_.predict()
        belief = filter_.update(observed, mask=mask, delay=delay)
        errors.append(float(np.linalg.norm(belief.mean - truth)))
        policy.act(belief, {"left": np.array([-1.0]), "right": np.array([1.0])})
    return float(np.mean(errors))


if __name__ == "__main__":
    for rate in (0.0, 0.2, 0.5):
        print(f"missing={rate:.1f} mean_error={run_trial(missing_rate=rate):.3f}")
