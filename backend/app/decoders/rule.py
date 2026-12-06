"""YAML-configurable rule-based decoder mapping segment features to symbols."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from app.core.features import SegmentFeatures
from app.decoders.base import DecodedSegment, Decoder


@dataclass(frozen=True, slots=True)
class _BinSpec:
    """Discretizer mapping one numeric SegmentFeatures attribute into named labels."""

    name: str
    feature: str
    unit: str
    circular: bool
    ranges: list[tuple[str, float | None, float | None]]


@dataclass(frozen=True, slots=True)
class _Rule:
    """Condition-to-symbol mapping rule."""

    when: dict[str, Any]
    symbol: str


def _default_config_path() -> Path:
    """Locate decoder.yaml across local repo layout, cwd, or environment override."""
    env_override = os.environ.get("FLYDECODE_DECODER_CONFIG")
    if env_override:
        return Path(env_override)

    candidates = [
        Path("config/decoder.yaml"),
        Path("../config/decoder.yaml"),
        Path(__file__).resolve().parents[3] / "config" / "decoder.yaml",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[-1]


def _normalize_value(value: float, *, unit: str, circular: bool) -> float:
    """Convert feature angle units if configured and wrap circular values to [-180, 180)."""
    if unit == "deg":
        val = float(np.rad2deg(value))
        if circular:
            val = ((val + 180.0) % 360.0) - 180.0
        return val
    if unit == "rad":
        val = float(value)
        if circular:
            val = ((val + np.pi) % (2.0 * np.pi)) - np.pi
        return val
    if unit == "raw":
        return float(value)
    raise ValueError(f"Unsupported unit {unit!r}; expected 'raw', 'rad', or 'deg'.")


def _in_range(
    val: float,
    low: float | None,
    high: float | None,
    *,
    circular: bool = False,
) -> bool:
    """Check half-open interval [low, high), supporting unbounded None and circular wrap."""
    if circular and low is not None and high is not None and low > high:
        return val >= low or val < high
    if low is not None and val < low:
        return False
    if high is not None and val >= high:
        return False
    return True


class RuleDecoder(Decoder):
    """Configurable rule-based decoder driven by `config/decoder.yaml`."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.unknown_symbol = str(config.get("unknown_symbol", "?"))
        self._bins = self._parse_bins(config.get("bins", {}))
        self._rules = self._parse_rules(config.get("rules", []))

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> RuleDecoder:
        """Load rule definitions from a YAML file (defaults to `config/decoder.yaml`)."""
        config_path = Path(path) if path is not None else _default_config_path()
        if not config_path.is_file():
            raise FileNotFoundError(f"Decoder config file not found: {config_path}")

        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)

        if not isinstance(data, Mapping):
            raise ValueError(f"Decoder config must be a YAML mapping: {config_path}")
        return cls(data)

    @staticmethod
    def _parse_bins(raw_bins: Mapping[str, Any]) -> dict[str, _BinSpec]:
        if not isinstance(raw_bins, Mapping):
            raise ValueError("'bins' must be a mapping.")

        parsed: dict[str, _BinSpec] = {}
        for bin_name, spec in raw_bins.items():
            if not isinstance(spec, Mapping) or "feature" not in spec or "ranges" not in spec:
                raise ValueError(f"Invalid bin spec for {bin_name!r}.")

            ranges: list[tuple[str, float | None, float | None]] = []
            for label, bounds in spec["ranges"].items():
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    raise ValueError(f"Range for {bin_name}.{label} must be [low, high].")
                low = None if bounds[0] is None else float(bounds[0])
                high = None if bounds[1] is None else float(bounds[1])
                ranges.append((str(label), low, high))

            parsed[str(bin_name)] = _BinSpec(
                name=str(bin_name),
                feature=str(spec["feature"]),
                unit=str(spec.get("unit", "raw")),
                circular=bool(spec.get("circular", False)),
                ranges=ranges,
            )
        return parsed

    @staticmethod
    def _parse_rules(raw_rules: list[Any]) -> list[_Rule]:
        if not isinstance(raw_rules, list):
            raise ValueError("'rules' must be a list.")

        parsed: list[_Rule] = []
        for idx, item in enumerate(raw_rules):
            if not isinstance(item, Mapping) or "when" not in item or "symbol" not in item:
                raise ValueError(f"Rule at index {idx} must define 'when' and 'symbol'.")
            when = item["when"]
            if not isinstance(when, Mapping) or not when:
                raise ValueError(f"Rule at index {idx} must have a non-empty 'when' mapping.")
            parsed.append(_Rule(when=dict(when), symbol=str(item["symbol"])))
        return parsed

    def _discretize(self, features: SegmentFeatures) -> dict[str, str]:
        """Map continuous segment features into configured bin labels."""
        labels: dict[str, str] = {}
        for bin_name, spec in self._bins.items():
            if not hasattr(features, spec.feature):
                raise ValueError(
                    f"Bin {bin_name!r} references unknown feature {spec.feature!r}."
                )
            raw_val = float(getattr(features, spec.feature))
            val = _normalize_value(raw_val, unit=spec.unit, circular=spec.circular)
            for label, low, high in spec.ranges:
                if _in_range(val, low, high, circular=spec.circular):
                    labels[bin_name] = label
                    break
        return labels

    def _matches_rule(
        self,
        rule: _Rule,
        labels: dict[str, str],
        features: SegmentFeatures,
    ) -> bool:
        for key, expected in rule.when.items():
            if key in self._bins:
                if labels.get(key) != expected:
                    return False
                continue

            if not hasattr(features, key):
                return False
            actual = getattr(features, key)
            if isinstance(expected, (list, tuple)) and len(expected) == 2:
                low = None if expected[0] is None else float(expected[0])
                high = None if expected[1] is None else float(expected[1])
                if not _in_range(float(actual), low, high):
                    return False
            elif actual != expected:
                return False
        return True

    def decode_segment(self, features: SegmentFeatures) -> DecodedSegment:
        """Decode one segment using the configured bins and rules."""
        labels = self._discretize(features)
        for rule in self._rules:
            if self._matches_rule(rule, labels, features):
                return DecodedSegment(
                    segment_id=features.segment_id,
                    symbol=rule.symbol,
                    confidence=1.0,
                )

        return DecodedSegment(
            segment_id=features.segment_id,
            symbol=self.unknown_symbol,
            confidence=0.0,
        )
