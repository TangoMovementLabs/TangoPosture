"""Passage distributions, reliable duration and repeatability checks via MovementCore."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

from movement_core.calibration import TimeInterval, check_repeatability, summarize_intervals

from .models import Passage


def summarize_examples(
    samples: list[tuple[float, float | None]],
    passages: list[Passage],
    max_gap: float,
    lower: float | None = None,
    upper: float | None = None,
    *,
    suggest_lower_pct: float = 10.0,
    suggest_upper_pct: float = 90.0,
    min_usable_samples: int = 2,
) -> dict[str, Any]:
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Maximum tracking gap must be finite and positive")
    if not (0.0 <= suggest_lower_pct < suggest_upper_pct <= 100.0):
        raise ValueError("Suggested percentiles must satisfy 0 <= lower < upper <= 100")
    if any(not math.isfinite(t) for t, _ in samples) or any(
        b[0] <= a[0] for a, b in pairwise(samples)
    ):
        raise ValueError("Evidence timestamps must be finite and strictly increasing")
    if not passages:
        raise ValueError("Not enough reliable samples; choose another passage or skip this metric")
    ordered = sorted(passages, key=lambda passage: passage.start)
    if any(left.end > right.start for left, right in pairwise(ordered)):
        raise ValueError("Example passages must not overlap")
    if (
        (lower is not None and (isinstance(lower, bool) or not math.isfinite(lower)))
        or (upper is not None and (isinstance(upper, bool) or not math.isfinite(upper)))
        or (lower is not None and upper is not None and lower > upper)
    ):
        raise ValueError("Acceptable range must have finite, ordered limits")
    intervals = [TimeInterval(start=passage.start, end=passage.end) for passage in passages]
    summary = summarize_intervals(
        samples,
        intervals,
        max_gap_seconds=max_gap,
        lower=lower,
        upper=upper,
        lower_percentile=suggest_lower_pct,
        upper_percentile=suggest_upper_pct,
        min_usable_samples=int(min_usable_samples),
    )
    return {
        "median": summary.median,
        "p10": summary.lower_quantile,
        "p90": summary.upper_quantile,
        "lower": summary.lower,
        "upper": summary.upper,
        "valid_duration": summary.valid_duration,
        "selected_duration": summary.selected_duration,
        "samples": summary.sample_count,
        "inside_fraction": summary.inside_fraction,
        "minimum_time": summary.minimum_time,
        "maximum_time": summary.maximum_time,
    }


def repeat_check(
    samples: list[tuple[float, float | None]],
    holds: list[Passage],
    max_gap: float,
) -> tuple[bool, str]:
    if len(holds) != 4:
        return False, "Capture neutral, change, return, and a fresh repetition"
    try:
        intervals = [TimeInterval(start=hold.start, end=hold.end) for hold in holds]
        result = check_repeatability(samples, intervals, max_gap_seconds=max_gap)
    except ValueError as error:
        return False, str(error)
    return result.passed, result.reason
