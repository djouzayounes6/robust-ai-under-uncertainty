"""Belief state representation with uncertainty tracking."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Belief:
    mean: np.ndarray
    covariance: np.ndarray
    missing_mask: np.ndarray

    def confidence(self):
        return float(np.exp(-np.trace(self.covariance)))

    def merge(self, other, weight=0.5):
        return Belief(weight * self.mean + (1 - weight) * other.mean,
                      weight * self.covariance + (1 - weight) * other.covariance,
                      self.missing_mask & other.missing_mask)
