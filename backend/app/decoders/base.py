"""Abstract decoder interface and result containers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from app.core.features import SegmentFeatures


@dataclass(frozen=True, slots=True)
class DecodedSegment:
    """Symbol assigned to a single movement segment."""

    segment_id: int
    symbol: str
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class DecodedResult:
    """Full decoded symbol sequence and assembled message."""

    symbols: list[str]
    message: str
    segments: list[DecodedSegment]


@dataclass(frozen=True, slots=True)
class AccuracyReport:
    """Symbol-level accuracy comparing decoded output against ground truth."""

    matched: int
    total: int
    accuracy: float
    exact_match: bool


class Decoder(ABC):
    """Common interface for rule-based and learned movement decoders."""

    @abstractmethod
    def decode_segment(self, features: SegmentFeatures) -> DecodedSegment:
        """Decode one segment's extracted feature vector into a symbol."""

    def decode(self, segments: Sequence[SegmentFeatures]) -> DecodedResult:
        """Decode a sequence of segment features and assemble the message."""
        decoded = [self.decode_segment(feat) for feat in segments]
        symbols = [item.symbol for item in decoded]
        return DecodedResult(
            symbols=symbols,
            message="".join(symbols),
            segments=decoded,
        )

    def decode_message(self, segments: Sequence[SegmentFeatures]) -> str:
        """Return only the assembled decoded message string."""
        return self.decode(segments).message


def evaluate_accuracy(
    predicted: Sequence[str] | str,
    ground_truth: Sequence[str] | str,
) -> AccuracyReport:
    """Measure symbol-level accuracy and exact match against ground truth."""
    pred_seq = list(predicted)
    truth_seq = list(ground_truth)
    total = max(len(pred_seq), len(truth_seq))
    if total == 0:
        return AccuracyReport(matched=0, total=0, accuracy=1.0, exact_match=True)

    matched = sum(1 for p, g in zip(pred_seq, truth_seq) if p == g)
    return AccuracyReport(
        matched=matched,
        total=total,
        accuracy=matched / total,
        exact_match=(pred_seq == truth_seq),
    )
