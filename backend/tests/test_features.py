"""Unit tests for per-segment 3D trajectory feature extraction."""

import numpy as np
import pytest

from app.core.features import (
    extract_segment_features,
    extract_single_segment_features,
)
from app.core.integrate import integrate_velocity
from app.core.saccade import detect_saccades
from app.core.segment import Segment, segment_movement


def test_straight_3d_segment_features_exact() -> None:
    t = np.linspace(0.0, 1.5, 151)
    # Constant velocity: speed = 2.0, azimuth = pi/4, elevation = pi/4
    vx = 1.0
    vy = 1.0
    vz = np.sqrt(2.0)
    vel = np.tile([vx, vy, vz], (len(t), 1))
    seg = Segment(0, 0, len(t), float(t[0]), float(t[-1]), float(t[-1] - t[0]))

    feat = extract_single_segment_features(t, vel, seg)

    assert feat.segment_id == 0
    assert np.isclose(feat.duration, 1.5)
    assert np.isclose(feat.path_length, 3.0)
    assert np.isclose(feat.net_displacement, 3.0)
    assert np.isclose(feat.tortuosity, 1.0)
    assert np.isclose(feat.peak_speed, 2.0)
    assert np.isclose(feat.mean_speed, 2.0)
    assert np.isclose(feat.azimuth, np.pi / 4)
    assert np.isclose(feat.elevation, np.pi / 4)
    assert feat.saccade_count == 0


def test_curved_semicircle_tortuosity_above_one() -> None:
    t = np.linspace(0.0, np.pi, 1001)
    radius = 2.0
    # Circular arc position: (R cos t, R sin t, 0) -> velocity (-R sin t, R cos t, 0)
    vel = np.column_stack([-radius * np.sin(t), radius * np.cos(t), np.zeros_like(t)])
    seg = Segment(0, 0, len(t), float(t[0]), float(t[-1]), float(t[-1]))

    feat = extract_single_segment_features(t, vel, seg)

    expected_arc = np.pi * radius
    expected_chord = 2.0 * radius
    assert np.isclose(feat.path_length, expected_arc, rtol=1e-3)
    assert np.isclose(feat.net_displacement, expected_chord, rtol=1e-3)
    assert np.isclose(feat.tortuosity, np.pi / 2.0, rtol=1e-3)


def test_closed_loop_and_stationary_tortuosity_edge_cases() -> None:
    t = np.linspace(0.0, 2.0 * np.pi, 1001)
    loop_vel = np.column_stack([-np.sin(t), np.cos(t), np.zeros_like(t)])
    loop_seg = Segment(0, 0, len(t), float(t[0]), float(t[-1]), float(t[-1]))

    loop_feat = extract_single_segment_features(t, loop_vel, loop_seg)
    assert loop_feat.path_length > 6.0
    assert loop_feat.net_displacement < 1e-4
    assert np.isinf(loop_feat.tortuosity)

    zero_vel = np.zeros((10, 3))
    zero_t = np.linspace(0.0, 0.9, 10)
    zero_seg = Segment(0, 0, 10, 0.0, 0.9, 0.9)
    zero_feat = extract_single_segment_features(zero_t, zero_vel, zero_seg)
    assert zero_feat.path_length == 0.0
    assert zero_feat.net_displacement == 0.0
    assert zero_feat.tortuosity == 1.0
    assert zero_feat.azimuth == 0.0
    assert zero_feat.elevation == 0.0


def test_cardinal_3d_azimuth_and_elevation_directions() -> None:
    t = np.array([0.0, 0.5, 1.0])
    seg = Segment(0, 0, 3, 0.0, 1.0, 1.0)

    cases = [
        ([1.0, 0.0, 0.0], 0.0, 0.0),
        ([0.0, 1.0, 0.0], np.pi / 2, 0.0),
        ([-1.0, 0.0, 0.0], np.pi, 0.0),
        ([0.0, -1.0, 0.0], -np.pi / 2, 0.0),
        ([0.0, 0.0, 1.0], 0.0, np.pi / 2),
        ([0.0, 0.0, -1.0], 0.0, -np.pi / 2),
    ]

    for vec, exp_az, exp_el in cases:
        vel = np.tile(vec, (3, 1))
        feat = extract_single_segment_features(t, vel, seg)
        assert np.isclose(feat.azimuth, exp_az)
        assert np.isclose(feat.elevation, exp_el)


def test_non_uniform_dt_time_weighted_mean_speed() -> None:
    # 10 samples closely packed over [0.0, 0.5] at speed 1.0, then 1 step [0.5, 1.0] at speed 3.0
    t_dense = np.linspace(0.0, 0.5, 11)
    # Use a discontinuity step at t=0.5 so interval [0, 0.5] is speed 1.0 and [0.5, 1.0] is speed 3.0
    t = np.concatenate([t_dense, [0.5, 1.0]])
    vel = np.zeros((len(t), 3))
    vel[:11, 0] = 1.0
    vel[11:, 0] = 3.0
    seg = Segment(0, 0, len(t), 0.0, 1.0, 1.0)

    feat = extract_single_segment_features(t, vel, seg)

    # Naive unweighted mean would be ~1.31; true time-weighted mean over [0,1] is 2.0
    assert np.isclose(feat.mean_speed, 2.0)
    assert np.isclose(feat.peak_speed, 3.0)


def test_end_to_end_core_pipeline_features_and_saccade_count() -> None:
    rng = np.random.default_rng(12)
    t = np.arange(0.0, 4.0, 0.01)
    vel = rng.normal(0.0, 0.005, size=(len(t), 3))

    # Bout 0 (0.5s -> 1.5s): starts +x then makes a sharp 90-deg turn to +y at 1.0s
    vel[50:100] += [0.8, 0.0, 0.0]
    vel[100:150] += [0.0, 0.8, 0.0]

    # Bout 1 (2.5s -> 3.3s): straight climb along (+x, +z)
    vel[250:330] += [0.6, 0.0, 0.6]

    seg_res = segment_movement(t, vel, smooth_window=5, min_duration=0.1, max_gap=0.05)
    positions = integrate_velocity(t, vel, stationary_mask=seg_res.stationary_mask)
    sac_res = detect_saccades(t, vel, active_mask=seg_res.active_mask, threshold=3.0, smooth_window=5)
    features = extract_segment_features(
        t,
        vel,
        seg_res.segments,
        positions=positions,
        saccades=sac_res.saccades,
    )

    assert len(features) == 2
    f0, f1 = features
    assert f0.saccade_count == 1
    assert f0.tortuosity > 1.2
    assert f1.saccade_count == 0
    assert np.isclose(f1.tortuosity, 1.0, atol=0.02)
    assert np.isclose(f1.elevation, np.pi / 4, atol=0.05)

    as_dict = f0.to_dict()
    assert set(as_dict) == {
        "segment_id",
        "start_idx",
        "end_idx",
        "start_time",
        "end_time",
        "duration",
        "path_length",
        "net_displacement",
        "tortuosity",
        "peak_speed",
        "mean_speed",
        "azimuth",
        "elevation",
        "saccade_count",
    }


def test_empty_segments_and_validation_errors() -> None:
    t = [0.0, 0.1, 0.2]
    vel = [[1.0, 0.0, 0.0]] * 3

    assert extract_segment_features(t, vel, []) == []

    with pytest.raises(ValueError, match="positions"):
        extract_segment_features(t, vel, [Segment(0, 0, 3, 0.0, 0.2, 0.2)], positions=[[0.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="out of bounds"):
        extract_single_segment_features(t, vel, Segment(0, 0, 5, 0.0, 0.2, 0.2))

    with pytest.raises(ValueError, match="empty slice"):
        extract_single_segment_features(t, vel, Segment(0, 2, 2, 0.2, 0.2, 0.0))
