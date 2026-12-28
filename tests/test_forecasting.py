import numpy as np
import pytest

from src.forecasting.croston_baseline import (
    rolling_croston,
    rolling_sba_croston,
)


@pytest.mark.parametrize(
    "train,actual",
    [
        ([10, 0, 0, 20, 0], [0, 5, 0]),
        ([0, 0, 0, 0], [0, 5, 0]),
        ([10, 20, 30], [15, 0, 25]),
    ],
)
def test_croston_output_length(train, actual):
    predictions = rolling_croston(train, actual)

    assert len(predictions) == len(actual)


@pytest.mark.parametrize(
    "forecast_function",
    [rolling_croston, rolling_sba_croston],
)
def test_forecasts_are_non_negative(forecast_function):
    predictions = forecast_function(
        [10, 0, 0, 20, 0],
        [0, 5, 0, 10],
    )

    assert np.all(predictions >= 0)


@pytest.mark.parametrize(
    "forecast_function",
    [rolling_croston, rolling_sba_croston],
)
def test_zero_demand_training_does_not_crash(forecast_function):
    predictions = forecast_function(
        [0, 0, 0, 0],
        [0, 5, 0],
    )

    assert len(predictions) == 3
    assert np.all(np.isfinite(predictions))


def test_sba_applies_bias_correction():
    train = [10, 0, 0, 20, 0]
    actual = [0, 5, 0]
    alpha = 0.2

    croston = rolling_croston(train, actual, alpha)
    sba = rolling_sba_croston(train, actual, alpha)

    expected = croston * (1 - alpha / 2)

    np.testing.assert_allclose(sba, expected)
