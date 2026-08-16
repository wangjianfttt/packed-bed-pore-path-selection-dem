#!/usr/bin/env python3
"""Conservative saved-interval forecast for the active P4 cloud remainder.

The primary runtime estimate intentionally uses the latest complete saved
interval.  This module adds a second, explicitly conservative estimate that
continues the recent median interval-to-interval slowdown.  It does not infer
solver progress beyond complete paired dumps and it never changes a job.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Sequence


@dataclass(frozen=True)
class TrendForecast:
    """Forecast measured from the latest complete saved step."""

    recent_interval_count: int
    rate_change_per_saved_interval: float
    remaining_hours: float | None
    final_predicted_rate_steps_per_hour: float | None


@dataclass(frozen=True)
class SavedOutputFreshness:
    """Freshness of the next expected complete paired saved frame."""

    expected_interval_hours: float
    stall_grace_hours: float
    prediction_overdue_minutes: float
    fresh: bool


def assess_saved_output_freshness(
    *,
    latest_step: int,
    target_step: int,
    next_saved_step: int,
    rate_steps_per_hour: float,
    prediction_overdue_minutes: float,
    minimum_grace_hours: float = 2.0,
    interval_grace_fraction: float = 0.5,
) -> SavedOutputFreshness:
    """Classify whether a running job's next complete output is overdue.

    The grace period scales with the measured save interval while retaining a
    two-hour minimum for filesystem and scheduler variability.  A completed
    target is always fresh because no further saved frame is expected.
    """

    if target_step < latest_step:
        raise ValueError("target_step cannot be below latest_step")
    if next_saved_step < latest_step or next_saved_step > target_step:
        raise ValueError("next_saved_step must lie between latest and target")
    if not math.isfinite(rate_steps_per_hour) or rate_steps_per_hour <= 0.0:
        raise ValueError("rate_steps_per_hour must be finite and positive")
    if not math.isfinite(prediction_overdue_minutes) or prediction_overdue_minutes < 0.0:
        raise ValueError("prediction_overdue_minutes must be finite and non-negative")
    if minimum_grace_hours < 0.0 or interval_grace_fraction < 0.0:
        raise ValueError("freshness grace parameters must be non-negative")

    expected_interval_hours = (
        (next_saved_step - latest_step) / rate_steps_per_hour
        if next_saved_step > latest_step
        else 0.0
    )
    stall_grace_hours = max(
        minimum_grace_hours,
        interval_grace_fraction * expected_interval_hours,
    )
    fresh = bool(
        latest_step >= target_step
        or prediction_overdue_minutes <= stall_grace_hours * 60.0
    )
    return SavedOutputFreshness(
        expected_interval_hours=expected_interval_hours,
        stall_grace_hours=stall_grace_hours,
        prediction_overdue_minutes=prediction_overdue_minutes,
        fresh=fresh,
    )


def recent_nonaccelerating_rate_change(
    rates: Sequence[float], *, window: int = 6
) -> tuple[int, float]:
    """Return a robust non-positive rate change per saved interval.

    The median of adjacent changes is used so one filesystem timestamp does
    not dominate the projection.  Positive changes are clipped to zero: this
    forecast is a downside check, not an optimistic acceleration model.
    """

    if window < 2:
        raise ValueError("window must contain at least two saved intervals")
    usable = [float(rate) for rate in rates if math.isfinite(rate) and rate > 0.0]
    usable = usable[-window:]
    if len(usable) < 2:
        return len(usable), 0.0
    changes = [current - previous for previous, current in zip(usable, usable[1:])]
    return len(usable), min(0.0, statistics.median(changes))


def project_from_latest_saved_step(
    *,
    latest_step: int,
    target_step: int,
    saved_interval_rates: Sequence[float],
    saved_step_interval: int = 250_000,
    trend_window: int = 6,
) -> TrendForecast:
    """Project remaining hours if the recent slowdown persists.

    A rate is predicted for each future saved interval.  The final partial
    interval uses the next trend-adjusted rate.  ``None`` is returned for time
    and final rate if the linear downside trend reaches a non-positive rate;
    that condition should be treated as an indeterminate/high-risk forecast.
    """

    if target_step < latest_step:
        raise ValueError("target_step cannot be below latest_step")
    if saved_step_interval <= 0:
        raise ValueError("saved_step_interval must be positive")

    usable = [
        float(rate)
        for rate in saved_interval_rates
        if math.isfinite(float(rate)) and float(rate) > 0.0
    ]
    count, change = recent_nonaccelerating_rate_change(
        usable, window=trend_window
    )
    if latest_step == target_step:
        final_rate = usable[-1] if usable else None
        return TrendForecast(count, change, 0.0, final_rate)
    if not usable:
        return TrendForecast(count, change, None, None)

    remaining_steps = target_step - latest_step
    latest_rate = usable[-1]
    hours = 0.0
    interval_index = 1
    final_rate = latest_rate
    while remaining_steps > 0:
        predicted_rate = latest_rate + change * interval_index
        if predicted_rate <= 0.0 or not math.isfinite(predicted_rate):
            return TrendForecast(count, change, None, None)
        chunk = min(saved_step_interval, remaining_steps)
        hours += chunk / predicted_rate
        remaining_steps -= chunk
        final_rate = predicted_rate
        interval_index += 1
    return TrendForecast(count, change, hours, final_rate)
