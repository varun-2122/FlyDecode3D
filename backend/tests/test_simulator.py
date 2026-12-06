"""Tests for the synthetic 3D fly simulator and ground-truth recovery via core/."""

import numpy as np
import pytest

from app.core.features import extract_segment_features
from app.core.integrate import integrate_velocity
from app.core.saccade import detect_saccades
from app.core.segment import segment_movement
from app.simulator.fly import CODEBOOK, simulate_fly


def test_codebook_is_bijective_and_seed_is_deterministic() -> None:
    keys = [
        (spec.azimuth_label, spec.elevation_label, spec.duration_label, spec.has_saccade)
        for spec in CODEBOOK.values()
    ]
    assert len(keys) == len(set(keys)) == len(CODEBOOK)

    sim1 = simulate_fly("fly3d", seed=7)
    sim2 = simulate_fly("FLY3D", seed=7)

    assert sim1.message == "FLY3D"
    assert sim1.true_symbols == ["F", "L", "Y", "3", "D"]
    assert np.array_equal(sim1.t, sim2.t)
    assert np.array_equal(sim1.velocity, sim2.velocity)
    assert np.array_equal(sim1.true_position, sim2.true_position)


def test_core_pipeline_recovers_ground_truth_path_and_segment_boundaries() -> None:
    sim = simulate_fly("FLY 3D!", fs=100.0, noise_std=0.012, seed=42)

    seg_res = segment_movement(sim.t, sim.velocity)
    pos_est = integrate_velocity(
        sim.t,
        sim.velocity,
        stationary_mask=seg_res.stationary_mask,
    )

    assert len(seg_res.segments) == len(sim.true_segments) == len("FLY 3D!")

    for est, truth in zip(seg_res.segments, sim.true_segments, strict=True):
        # Smooth 15% ramp edges shift hysteresis entry/exit by a few samples
        assert abs(est.start_idx - truth.start_idx) <= 5
        assert abs(est.end_idx - truth.end_idx) <= 5

    max_pos_err = float(np.max(np.linalg.norm(pos_est - sim.true_position, axis=1)))
    assert max_pos_err < 0.05


def test_saccades_and_3d_directions_preserved_on_simulated_message() -> None:
    # Mix straight + saccade symbols across climbs, dives, level flights, short & long
    msg = "A1Z?+ "
    sim = simulate_fly(msg, fs=100.0, noise_std=0.01, seed=123)

    seg_res = segment_movement(sim.t, sim.velocity)
    pos_est = integrate_velocity(
        sim.t,
        sim.velocity,
        stationary_mask=seg_res.stationary_mask,
    )
    sac_res = detect_saccades(
        sim.t,
        sim.velocity,
        active_mask=seg_res.active_mask,
        threshold=3.0,
        smooth_window=5,
    )
    feats = extract_segment_features(
        sim.t,
        sim.velocity,
        seg_res.segments,
        positions=pos_est,
        saccades=sac_res.saccades,
    )

    assert len(feats) == len(msg)

    for ch, feat in zip(msg, feats, strict=True):
        spec = CODEBOOK[ch]
        # Duration bucket boundary is 0.50s (short=0.30s, long=0.70s)
        if spec.duration_label == "short":
            assert feat.duration < 0.45
        else:
            assert feat.duration > 0.55

        # Saccade presence matches ground truth
        if spec.has_saccade:
            assert feat.saccade_count >= 1
            assert feat.tortuosity > 1.05
        else:
            assert feat.saccade_count == 0

        # Circular azimuth difference and elevation match codebook target
        az_diff = abs(np.arctan2(np.sin(feat.azimuth - spec.azimuth), np.cos(feat.azimuth - spec.azimuth)))
        assert az_diff < np.deg2rad(15.0)
        assert abs(feat.elevation - spec.elevation) < np.deg2rad(10.0)


def test_zupt_reduces_drift_under_sensor_bias() -> None:
    sim = simulate_fly(
        "HELLO",
        fs=100.0,
        pause_duration=0.8,
        noise_std=0.01,
        drift_bias=[0.025, -0.02, 0.015],
        seed=9,
    )

    seg_res = segment_movement(sim.t, sim.velocity)
    pos_raw = integrate_velocity(sim.t, sim.velocity)
    pos_zupt = integrate_velocity(sim.t, sim.velocity, stationary_mask=seg_res.stationary_mask)

    raw_end_err = float(np.linalg.norm(pos_raw[-1] - sim.true_position[-1]))
    zupt_end_err = float(np.linalg.norm(pos_zupt[-1] - sim.true_position[-1]))

    assert zupt_end_err < raw_end_err * 0.4


def test_simulator_validation_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        simulate_fly("")

    with pytest.raises(ValueError, match="Unsupported"):
        simulate_fly("HELLO~")

    with pytest.raises(ValueError, match="fs"):
        simulate_fly("A", fs=0.0)

    with pytest.raises(ValueError, match="cruise_speed"):
        simulate_fly("A", cruise_speed=-1.0)

    with pytest.raises(ValueError, match="pause_duration"):
        simulate_fly("A", pause_duration=0.01)

    with pytest.raises(ValueError, match="noise_std"):
        simulate_fly("A", noise_std=-0.1)

    with pytest.raises(ValueError, match="drift_bias"):
        simulate_fly("A", drift_bias=[1.0, 2.0])
