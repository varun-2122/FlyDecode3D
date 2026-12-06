"""Unit tests for adaptive movement segmentation with hysteresis."""

import numpy as np
import pytest

from app.core.integrate import integrate_velocity
from app.core.segment import (
    compute_adaptive_thresholds,
    segment_movement,
    smooth_speed,
)


def test_adaptive_segmentation_separates_bouts_from_noisy_pauses() -> None:
    rng = np.random.default_rng(42)
    fs = 100.0
    t = np.arange(0.0, 5.0, 1.0 / fs)  # 500 samples

    vel = rng.normal(0.0, 0.01, size=(len(t), 3))
    # Flight bout 1: 1.00s -> 1.80s in 3D
    vel[100:180] += np.array([0.4, 0.3, 0.2])
    # Flight bout 2: 3.00s -> 3.60s faster climb
    vel[300:360] += np.array([-0.6, 0.5, 0.4])

    result = segment_movement(t, vel, smooth_window=5, min_duration=0.1, max_gap=0.05)

    assert len(result.segments) == 2

    seg0, seg1 = result.segments
    assert seg0.segment_id == 0
    assert seg1.segment_id == 1
    assert abs(seg0.start_time - 1.00) <= 0.03
    assert abs(seg0.end_time - 1.79) <= 0.03
    assert abs(seg1.start_time - 3.00) <= 0.03
    assert abs(seg1.end_time - 3.59) <= 0.03

    assert np.array_equal(result.stationary_mask, ~result.active_mask)
    assert np.all(result.segment_ids[result.stationary_mask] == -1)
    assert np.all(result.segment_ids[seg0.start_idx : seg0.end_idx] == 0)
    assert np.all(result.segment_ids[seg1.start_idx : seg1.end_idx] == 1)


def test_adaptive_threshold_scales_with_noise_floor() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 4.0, 0.01)

    low_noise_vel = rng.normal(0.0, 0.01, size=(len(t), 3))
    low_noise_vel[150:220] += np.array([0.5, 0.0, 0.0])

    high_noise_vel = rng.normal(0.0, 0.15, size=(len(t), 3))
    high_noise_vel[150:220] += np.array([1.8, 0.5, 0.0])

    low_res = segment_movement(t, low_noise_vel)
    high_res = segment_movement(t, high_noise_vel)

    assert high_res.theta_high > low_res.theta_high
    assert len(low_res.segments) == 1
    assert len(high_res.segments) == 1


def test_hysteresis_prevents_flicker_between_thresholds() -> None:
    # Build 3D velocity with known baseline noise so MAD > 0 and theta_low < 0.07 < theta_high
    rng = np.random.default_rng(123)
    t_dense = np.arange(0.0, 3.0, 0.01)
    vel = rng.normal(0.0, 0.02, size=(len(t_dense), 3))
    # Sub-threshold bump at 0.07 (above theta_low, below theta_high) -> must NOT start a segment
    vel[30:50] = np.array([0.07, 0.0, 0.0])
    # Single bout: high -> dip to 0.07 -> high -> back to pause
    vel[120:150] = np.array([0.8, 0.0, 0.0])
    vel[150:170] = np.array([0.07, 0.0, 0.0])
    vel[170:200] = np.array([0.8, 0.0, 0.0])

    res = segment_movement(
        t_dense,
        vel,
        smooth_window=1,
        k_high=4.5,
        k_low=1.0,
        min_duration=0.05,
        max_gap=0.0,
    )

    assert res.theta_low < 0.07 < res.theta_high
    assert len(res.segments) == 1
    assert res.segments[0].start_idx == 120
    assert 199 <= res.segments[0].end_idx <= 202


def test_merge_short_gaps_and_drop_short_segments() -> None:
    t = np.arange(0.0, 3.0, 0.01)
    vel = np.zeros((len(t), 3))

    # Isolated 2-sample burst (duration = 0.01s < min_duration 0.05s) -> dropped
    vel[20:22] = [1.0, 0.0, 0.0]

    # Split bout separated by a 0.03s gap (indices 120..123) < max_gap 0.05s -> merged
    vel[100:120] = [1.0, 0.0, 0.0]
    vel[123:145] = [1.0, 0.0, 0.0]

    # Separate bout after a 0.20s pause -> remains separate
    vel[165:190] = [0.0, 1.0, 0.0]

    res = segment_movement(
        t,
        vel,
        smooth_window=1,
        min_duration=0.05,
        max_gap=0.05,
    )

    assert len(res.segments) == 2
    assert res.segments[0].start_idx == 100
    assert res.segments[0].end_idx == 145
    # Merged gap indices must be marked active too
    assert np.all(res.active_mask[100:145])
    assert res.segments[1].start_idx == 165
    assert res.segments[1].end_idx == 190


def test_zupt_integration_with_segmentation_mask() -> None:
    t = np.arange(0.0, 4.0, 0.01)
    vel = np.full((len(t), 3), [0.02, -0.01, 0.01])  # biased stationary drift
    vel[150:250] = [1.0, 0.5, -0.5]  # 1.0s bout (indices 150..249)

    seg = segment_movement(t, vel, smooth_window=1, min_duration=0.1, max_gap=0.05)
    pos_zupt = integrate_velocity(t, vel, stationary_mask=seg.stationary_mask)
    pos_raw = integrate_velocity(t, vel)

    assert len(seg.segments) == 1
    # Before bout starts, position stays pinned at origin
    assert np.allclose(pos_zupt[:150], 0.0)
    # After bout ends, position stays constant (zero drift) unlike raw integration
    assert np.allclose(pos_zupt[250:], pos_zupt[250])
    assert np.linalg.norm(pos_raw[-1] - pos_raw[250]) > 0.03


def test_constant_or_zero_velocity_yields_no_segments() -> None:
    t = np.arange(0.0, 1.0, 0.01)
    zeros = np.zeros((len(t), 3))
    constant = np.tile([0.5, 0.2, -0.1], (len(t), 1))

    for vel in (zeros, constant):
        res = segment_movement(t, vel)
        assert res.segments == []
        assert not np.any(res.active_mask)
        assert np.all(res.stationary_mask)
        assert np.all(res.segment_ids == -1)


def test_high_flight_duty_cycle_still_detects_bouts() -> None:
    rng = np.random.default_rng(5)
    t = np.arange(0.0, 4.0, 0.01)
    vel = rng.normal(0.0, 0.01, size=(len(t), 3))
    # 75% of the recording is active flight (>50% duty cycle)
    vel[20:170] += [0.8, 0.0, 0.0]
    vel[220:370] += [0.0, 0.8, 0.0]

    res = segment_movement(t, vel)

    assert len(res.segments) == 2
    assert res.theta_high < 0.2


def test_smooth_speed_edge_preservation_and_validation() -> None:
    constant = np.full(10, 3.0)
    assert np.allclose(smooth_speed(constant, window=5), 3.0)
    assert np.allclose(smooth_speed(constant, window=1), 3.0)

    with pytest.raises(ValueError, match="odd"):
        smooth_speed(constant, window=4)

    with pytest.raises(ValueError, match="odd"):
        smooth_speed(constant, window=0)

    with pytest.raises(TypeError, match="integer"):
        smooth_speed(constant, window=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="k_low"):
        compute_adaptive_thresholds(constant, k_high=1.0, k_low=2.0)

    with pytest.raises(ValueError, match="non-negative"):
        segment_movement([0.0, 0.1], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], min_duration=-0.1)
