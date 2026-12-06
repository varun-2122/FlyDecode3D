"""Unit tests for 3D saccade detection."""

import numpy as np
import pytest

from app.core.saccade import compute_heading_change_rate, detect_saccades
from app.core.segment import segment_movement


def test_detects_3d_turn_saccades_and_turn_angles() -> None:
    fs = 100.0
    t = np.arange(0.0, 3.0, 1.0 / fs)  # 300 samples
    heading = np.zeros((len(t), 3))

    # Straight flight along +x (0.0s -> 1.0s)
    heading[:100] = [1.0, 0.0, 0.0]

    # Saccade 1: smooth 90-degree pitch up (+x -> +z) over 50 ms (indices 100..104)
    angles1 = np.linspace(0.0, np.pi / 2, 7)[1:-1]
    heading[100:105] = np.column_stack([np.cos(angles1), np.zeros_like(angles1), np.sin(angles1)])
    heading[105:200] = [0.0, 0.0, 1.0]

    # Saccade 2: smooth 90-degree turn (+z -> -y) over 50 ms (indices 200..204)
    angles2 = np.linspace(0.0, np.pi / 2, 7)[1:-1]
    heading[200:205] = np.column_stack([np.zeros_like(angles2), -np.sin(angles2), np.cos(angles2)])
    heading[205:] = [0.0, -1.0, 0.0]

    vel = 0.8 * heading
    result = detect_saccades(t, vel, threshold=3.0, smooth_window=3)

    assert len(result.saccades) == 2
    s0, s1 = result.saccades

    assert s0.saccade_id == 0
    assert s1.saccade_id == 1
    assert abs(s0.peak_time - 1.02) <= 0.03
    assert abs(s1.peak_time - 2.02) <= 0.03
    assert abs(s0.turn_angle - np.pi / 2) < 0.15
    assert abs(s1.turn_angle - np.pi / 2) < 0.15

    assert result.saccade_mask[s0.peak_idx]
    assert result.saccade_mask[s1.peak_idx]
    assert not np.any(result.saccade_mask[:90])
    assert not np.any(result.saccade_mask[115:190])
    assert not np.any(result.saccade_mask[215:])


def test_straight_noisy_flight_produces_no_saccades() -> None:
    rng = np.random.default_rng(11)
    t = np.arange(0.0, 3.0, 0.01)
    base_vel = np.tile([0.6, 0.4, 0.2], (len(t), 1))
    noisy_vel = base_vel + rng.normal(0.0, 0.015, size=base_vel.shape)

    result = detect_saccades(t, noisy_vel, threshold=3.0, smooth_window=5)

    assert result.saccades == []
    assert not np.any(result.saccade_mask)


def test_stationary_pauses_and_bout_transitions_do_not_trigger_saccades() -> None:
    rng = np.random.default_rng(99)
    t = np.arange(0.0, 4.0, 0.01)
    vel = rng.normal(0.0, 0.01, size=(len(t), 3))

    # Bout 1 flies along +x, Bout 2 flies along -z after a pause
    vel[80:160] += [0.7, 0.0, 0.0]
    vel[240:320] += [0.0, 0.0, -0.7]

    seg = segment_movement(t, vel, smooth_window=5, min_duration=0.1, max_gap=0.05)
    result = detect_saccades(
        t,
        vel,
        active_mask=seg.active_mask,
        threshold=3.0,
        smooth_window=5,
    )

    assert len(seg.segments) == 2
    assert result.saccades == []
    assert np.all(result.turn_rate[seg.stationary_mask] == 0.0)


def test_min_separation_keeps_stronger_peak() -> None:
    t = np.arange(0.0, 1.0, 0.01)
    vel = np.tile([1.0, 0.0, 0.0], (len(t), 1))

    # Peak 1 at index 30 (30 deg turn), Peak 2 at index 33 (90 deg turn to 120 deg)
    vel[30:33] = [np.cos(np.pi / 6), np.sin(np.pi / 6), 0.0]
    vel[33:] = [np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3), 0.0]

    # Without separation filter, both 30 and 33 are separate spikes
    both = detect_saccades(t, vel, threshold=3.0, smooth_window=1, min_separation=0.0)
    assert len(both.saccades) == 2

    # With min_separation=0.05s (> 0.03s gap), stronger peak at 33 wins
    merged = detect_saccades(t, vel, threshold=3.0, smooth_window=1, min_separation=0.05)
    assert len(merged.saccades) == 1
    assert merged.saccades[0].peak_idx == 33


def test_step_turn_unsmoothed_and_non_uniform_dt_zero_guard() -> None:
    t = np.array([0.0, 0.1, 0.1, 0.2, 0.35])
    vel = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],  # dt == 0 here -> guarded as 0 rad/s
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],  # 90-deg turn over dt = 0.15s -> rate ~10.47 rad/s
        ]
    )

    turn_rate, _, _ = compute_heading_change_rate(t, vel, smooth_window=1)
    assert turn_rate[2] == 0.0
    assert np.isclose(turn_rate[4], (np.pi / 2) / 0.15)


def test_min_turn_angle_filters_tiny_wobble() -> None:
    t = np.arange(0.0, 1.0, 0.01)
    vel = np.tile([1.0, 0.0, 0.0], (len(t), 1))
    # Tiny 3-degree twitch in 10ms gives ~5.2 rad/s rate, but tiny angle
    angle = np.deg2rad(3.0)
    vel[40:] = [np.cos(angle), np.sin(angle), 0.0]

    unfiltered = detect_saccades(t, vel, threshold=3.0, smooth_window=1, min_turn_angle=0.0)
    filtered = detect_saccades(t, vel, threshold=3.0, smooth_window=1, min_turn_angle=0.15)

    assert len(unfiltered.saccades) == 1
    assert filtered.saccades == []


def test_validation_errors() -> None:
    t = [0.0, 0.1, 0.2]
    vel = [[1.0, 0.0, 0.0]] * 3

    with pytest.raises(ValueError, match="threshold"):
        detect_saccades(t, vel, threshold=0.0)

    with pytest.raises(ValueError, match="smooth_window"):
        detect_saccades(t, vel, smooth_window=2)

    with pytest.raises(ValueError, match="min_speed"):
        detect_saccades(t, vel, min_speed=-0.1)

    with pytest.raises(TypeError, match="boolean"):
        detect_saccades(t, vel, active_mask=[1, 0, 1])

    with pytest.raises(ValueError, match="active_mask"):
        detect_saccades(t, vel, active_mask=[True, False])
