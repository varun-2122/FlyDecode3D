"""Tests for decoder interface, YAML RuleDecoder, accuracy, and sample_fly.csv."""

import csv
from pathlib import Path

import numpy as np
import pytest

from app.core.features import SegmentFeatures, extract_segment_features
from app.core.integrate import integrate_velocity
from app.core.saccade import detect_saccades
from app.core.segment import segment_movement
from app.decoders import RuleDecoder, evaluate_accuracy
from app.simulator.fly import CODEBOOK, simulate_fly


def _run_pipeline(t: np.ndarray, velocity: np.ndarray, decoder: RuleDecoder):
    seg_res = segment_movement(t, velocity)
    pos = integrate_velocity(t, velocity, stationary_mask=seg_res.stationary_mask)
    sac_res = detect_saccades(t, velocity, active_mask=seg_res.active_mask)
    features = extract_segment_features(
        t,
        velocity,
        seg_res.segments,
        positions=pos,
        saccades=sac_res.saccades,
    )
    return decoder.decode(features), features


def test_rule_decoder_recovers_entire_48_symbol_alphabet() -> None:
    alphabet = "".join(CODEBOOK.keys())
    sim = simulate_fly(alphabet, fs=100.0, noise_std=0.01, seed=42)
    decoder = RuleDecoder.from_yaml()

    decoded, features = _run_pipeline(sim.t, sim.velocity, decoder)
    report = evaluate_accuracy(decoded.symbols, sim.true_symbols)

    assert len(features) == len(alphabet)
    assert report.matched == len(alphabet)
    assert report.accuracy == 1.0
    assert report.exact_match is True
    assert decoded.message == alphabet


def test_rule_decoder_recovers_sample_fly_csv() -> None:
    csv_path = Path(__file__).resolve().parents[2] / "data" / "sample_fly.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["t", "vx", "vy", "vz"]
        rows = [(float(r["t"]), float(r["vx"]), float(r["vy"]), float(r["vz"])) for r in reader]

    data = np.asarray(rows, dtype=np.float64)
    t = data[:, 0]
    velocity = data[:, 1:4]

    decoder = RuleDecoder.from_yaml()
    decoded, _ = _run_pipeline(t, velocity, decoder)

    assert decoded.message == "FLY3D"


def test_custom_in_memory_rule_config_without_simulator_scheme() -> None:
    decoder = RuleDecoder(
        {
            "unknown_symbol": "*",
            "bins": {
                "speed_band": {
                    "feature": "mean_speed",
                    "ranges": {
                        "slow": [0.0, 0.5],
                        "fast": [0.5, None],
                    },
                }
            },
            "rules": [
                {"when": {"speed_band": "slow", "duration": [0.0, 0.5]}, "symbol": "."},
                {"when": {"speed_band": "fast", "duration": [0.5, None]}, "symbol": "-"},
            ],
        }
    )

    f_dot = SegmentFeatures(0, 0, 10, 0.0, 0.2, 0.2, 0.06, 0.06, 1.0, 0.35, 0.3, 0.0, 0.0, 0)
    f_dash = SegmentFeatures(1, 10, 30, 0.2, 0.9, 0.7, 0.7, 0.7, 1.0, 1.1, 1.0, 0.0, 0.0, 0)
    f_unknown = SegmentFeatures(2, 30, 40, 0.9, 1.1, 0.2, 0.2, 0.2, 1.0, 1.0, 0.9, 0.0, 0.0, 0)

    result = decoder.decode([f_dot, f_dash, f_unknown])
    assert result.message == ".-*"
    assert result.segments[0].confidence == 1.0
    assert result.segments[2].confidence == 0.0


def test_circular_azimuth_wraparound_at_pi() -> None:
    decoder = RuleDecoder.from_yaml()

    for deg in (135.0, 179.9, 180.0, -180.0, -179.9, -135.1):
        feat = SegmentFeatures(
            segment_id=0,
            start_idx=0,
            end_idx=30,
            start_time=0.0,
            end_time=0.3,
            duration=0.3,
            path_length=0.2,
            net_displacement=0.2,
            tortuosity=1.0,
            peak_speed=0.8,
            mean_speed=0.6,
            azimuth=float(np.deg2rad(deg)),
            elevation=0.0,
            saccade_count=0,
        )
        assert decoder.decode_segment(feat).symbol == "C"


def test_evaluate_accuracy_handles_empty_and_mismatched_lengths() -> None:
    empty = evaluate_accuracy([], [])
    assert empty.accuracy == 1.0
    assert empty.exact_match is True

    partial = evaluate_accuracy("FLX", "FLY3D")
    assert partial.matched == 2
    assert partial.total == 5
    assert np.isclose(partial.accuracy, 0.4)
    assert partial.exact_match is False


def test_decoder_config_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RuleDecoder.from_yaml(tmp_path / "missing.yaml")

    bad_unit = RuleDecoder(
        {
            "bins": {"az": {"feature": "azimuth", "unit": "turns", "ranges": {"E": [0, 1]}}},
            "rules": [],
        }
    )
    feat = SegmentFeatures(0, 0, 2, 0.0, 0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.0, 0.0, 0)
    with pytest.raises(ValueError, match="Unsupported unit"):
        bad_unit.decode_segment(feat)

    bad_feature = RuleDecoder(
        {
            "bins": {"x": {"feature": "nonexistent", "ranges": {"a": [0, 1]}}},
            "rules": [],
        }
    )
    with pytest.raises(ValueError, match="unknown feature"):
        bad_feature.decode_segment(feat)

    with pytest.raises(ValueError, match="Invalid bin spec"):
        RuleDecoder({"bins": {"az": {"feature": "azimuth"}}})

    with pytest.raises(ValueError, match="when"):
        RuleDecoder({"rules": [{"symbol": "A"}]})
