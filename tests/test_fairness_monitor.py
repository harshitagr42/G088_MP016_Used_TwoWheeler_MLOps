import numpy as np
import pandas as pd

from twowheeler.fairness_monitor import calculate_group_mae


def test_group_mae():
    actual = [100, 200, 300]
    predicted = [110, 180, 330]

    result = calculate_group_mae(actual, predicted)

    assert result == 20.0


def test_group_mae_perfect_predictions():
    actual = [100, 200, 300]
    predicted = [100, 200, 300]

    result = calculate_group_mae(actual, predicted)

    assert result == 0.0


def test_group_mae_numpy_arrays():
    actual = np.array([10, 20, 30])
    predicted = np.array([12, 18, 35])

    result = calculate_group_mae(actual, predicted)

    assert result == 3.0
