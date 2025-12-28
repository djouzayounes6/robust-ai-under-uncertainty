"""Kalman-style filter robust to delayed and dropped observations."""
import numpy as np

from .belief import Belief


class RobustFilter:
    def __init__(self, process_noise=0.1, observation_noise=0.5, max_delay=3):
        self.process_noise = process_noise
        self.observation_noise = observation_noise
        self.max_delay = max_delay
        self.belief = None
        self.pending = []

    def reset(self, state, covariance=None):
        dimension = len(state)
        self.belief = Belief(np.asarray(state, dtype="float32"),
                             np.eye(dimension, dtype="float32") * 0.1 if covariance is None else covariance,
                             np.ones(dimension, dtype=bool))

    def predict(self, transition=np.array([[1.0]])):
        self.belief.mean = transition @ self.belief.mean
        self.belief.covariance = (transition @ self.belief.covariance @ transition.T
                                  + np.eye(len(self.belief.mean)) * self.process_noise)
        return self.belief

    def update(self, observation, mask=None, delay=0):
        if delay > self.max_delay:
            return self.belief
        observation = np.asarray(observation, dtype="float32")
        mask = np.ones_like(observation, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        gain = self.belief.covariance @ np.linalg.inv(
            self.belief.covariance + np.eye(len(observation)) * self.observation_noise)
        residual = np.where(mask, observation - self.belief.mean, 0.0)
        self.belief.mean = self.belief.mean + gain @ residual
        self.belief.covariance = (np.eye(len(observation)) - gain) @ self.belief.covariance
        self.belief.missing_mask &= mask
        return self.belief
