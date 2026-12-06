"""Core signal processing and trajectory reconstruction algorithms."""

from app.core.features import (
    SegmentFeatures,
    extract_segment_features,
    extract_single_segment_features,
)
from app.core.integrate import (
    apply_zero_velocity_update,
    compute_speed,
    integrate_velocity,
)
from app.core.saccade import (
    Saccade,
    SaccadeResult,
    compute_heading_change_rate,
    compute_heading_vectors,
    detect_saccades,
)
from app.core.segment import (
    AdaptiveThresholds,
    Segment,
    SegmentationResult,
    compute_adaptive_thresholds,
    segment_movement,
    smooth_speed,
)

__all__ = [
    "AdaptiveThresholds",
    "Saccade",
    "SaccadeResult",
    "Segment",
    "SegmentFeatures",
    "SegmentationResult",
    "apply_zero_velocity_update",
    "compute_adaptive_thresholds",
    "compute_heading_change_rate",
    "compute_heading_vectors",
    "compute_speed",
    "detect_saccades",
    "extract_segment_features",
    "extract_single_segment_features",
    "integrate_velocity",
    "segment_movement",
    "smooth_speed",
]
