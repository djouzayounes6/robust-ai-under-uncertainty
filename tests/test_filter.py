"""Tests for belief updates under missing observations."""
import numpy as np

from src.filter import RobustFilter


def test_missing_observation_does_not_move_mean():
    filter_ = RobustFilter()
    filter_.reset([1.0])
    filter_.update(np.array([9.0]), mask=np.array([False]))
    assert abs(float(filter_.belief.mean[0]) - 1.0) < 1e-6
