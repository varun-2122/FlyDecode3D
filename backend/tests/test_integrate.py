"""Unit tests for 3D trapezoidal integration and zero-velocity updates."""

import numpy as np
import pytest

from app.core.integrate import (
    apply_zero_velocity_update,
    compute_speed,
    integrate_velocity,
)


def test_constant_3d_velocity_non_uniform_dt() -> None:
    t = np.array([0.0, 0.1, 0.35, 1.0])
    vel = np.tile(np.array([1.5, -2.0, 0.5]), (len(t), 1))
    p0 = np.array([1.0, 2.0, -1.0])

    pos = integrate_velocity(t, vel, p0=p0)
    expected = p0 + t[:, np.newaxis] * np.array([1.5, -2.0, 0.5])

    assert pos.shape == (4, 3)
    assert np.allclose(pos, expected, atol=1e-12)


def test_linear_acceleration_exact_trapezoidal() -> None:
    t = np.linspace(0.0, 2.0, 21)
    accel = np.array([2.0, -1.0, 4.0])
    vel = t[:, np.newaxis] * accel

    pos = integrate_velocity(t, vel)
    expected = 0.5 * (t[:, np.newaxis] ** 2) * accel

    assert np.allclose(pos, expected, atol=1e-12)


def test_compute_speed_3d() -> None:
    vel = np.array([[3.0, 4.0, 0.0], [1.0, 2.0, 2.0]])
    speeds = compute_speed(vel)
    assert np.allclose(speeds, [5.0, 3.0])


def test_zupt_with_speed_threshold_eliminates_stationary_drift() -> None:
    # 1s pause with biased sensor drift -> 1s clean flight -> 1s pause with drift
    t = np.array([0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 2.5, 3.0])
    vel = np.array(
        [
            [0.02, 0.01, -0.01],  # pause (speed ~0.024 < 0.05)
            [0.02, 0.01, -0.01],  # pause
            [0.02, 0.01, -0.01],  # pause
            [1.0, 0.0, 0.0],      # flight start
            [1.0, 0.0, 0.0],      # flight end
            [0.02, 0.01, -0.01],  # pause
            [0.02, 0.01, -0.01],  # pause
            [0.02, 0.01, -0.01],  # pause
        ]
    )

    pos_no_zupt = integrate_velocity(t, vel)
    pos_zupt = integrate_velocity(t, vel, zupt_threshold=0.05)

    # Without ZUPT, stationary bias causes noticeable drift away from [1, 0, 0]
    assert not np.allclose(pos_no_zupt[-1], [1.0, 0.0, 0.0], atol=1e-3)

    # With ZUPT, stationary periods contribute zero motion and total displacement is exact
    assert np.allclose(pos_zupt[0:3], 0.0)
    assert np.allclose(pos_zupt[4:], [1.0, 0.0, 0.0])


def test_zupt_with_stationary_mask_does_not_mutate_input() -> None:
    vel = np.array([[0.5, 0.5, 0.5], [2.0, 0.0, 0.0], [0.4, 0.1, 0.0]])
    vel_copy = vel.copy()
    mask = np.array([True, False, True])

    cleaned = apply_zero_velocity_update(vel, stationary_mask=mask)

    assert np.array_equal(vel, vel_copy)
    assert np.allclose(cleaned, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def test_single_sample_returns_initial_position() -> None:
    pos = integrate_velocity([0.5], [[1.0, 2.0, 3.0]], p0=[4.0, 5.0, 6.0])
    assert pos.shape == (1, 3)
    assert np.allclose(pos, [[4.0, 5.0, 6.0]])


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        integrate_velocity([], np.empty((0, 3)))

    with pytest.raises(ValueError, match="shape"):
        integrate_velocity([0.0, 0.1], [[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError, match="Length mismatch"):
        integrate_velocity([0.0, 0.1, 0.2], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="non-decreasing"):
        integrate_velocity([0.0, 0.2, 0.1], np.zeros((3, 3)))

    with pytest.raises(ValueError, match="finite"):
        integrate_velocity([0.0, np.nan], np.zeros((2, 3)))

    with pytest.raises(ValueError, match="finite"):
        integrate_velocity([0.0, 0.1], [[0.0, 0.0, 0.0], [np.inf, 0.0, 0.0]])

    with pytest.raises(ValueError, match="not both"):
        apply_zero_velocity_update(
            [[0.0, 0.0, 0.0]],
            stationary_mask=[True],
            speed_threshold=0.1,
        )

    with pytest.raises(TypeError, match="boolean"):
        apply_zero_velocity_update([[0.0, 0.0, 0.0]], stationary_mask=[1])

    with pytest.raises(ValueError, match="non-negative"):
        apply_zero_velocity_update([[0.0, 0.0, 0.0]], speed_threshold=-0.1)
