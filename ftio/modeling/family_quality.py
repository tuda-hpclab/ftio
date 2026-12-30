"""
Checks for a phase family. They only inform the user: neither the matching nor
the models change.

Is the family real?
  unclear_match     the member whose match was the closest call (Match.margin)
  off_trend         how far the members are from their trend of a descriptor
                    the matcher did not use (bytes_per_rank)
How good is the prediction?
  holdout_error     error for the largest rank count, fitted without it

Author: Albani Alvarado Mauriello
Copyright (c) 2024-2026 TU Darmstadt, Germany
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/FTIO/blob/main/LICENSE
"""

from __future__ import annotations

import warnings
from collections import defaultdict

import numpy as np
from scipy.stats import theilslopes

from ftio.modeling.phase_matcher import Match
from ftio.modeling.phase_vector import PhaseVector
from ftio.parse.ftio_to_extrap import build_experiment, fit_models
from ftio.parse.record import Record

# limits chosen on the synthetic and HACC-IO/IOR r1 tables (2026-12-23)
MIN_MARGIN = 0.1  # below: another matching was almost as good
MAX_OFF_TREND = 0.25  # above: typically more than 28 % (e^0.25) off the trend
MIN_TREND_RANKS = 3  # through 2 rank counts, every trend fits
MIN_HOLDOUT_RANKS = 4  # 3 to fit, 1 to predict


def unclear_match(matches: list[Match]) -> Match | None:
    """The match with the smallest margin, None if no match has a margin."""
    known = [m for m in matches if np.isfinite(m.margin)]
    return min(known, key=lambda m: m.margin) if known else None


def off_trend(members: list[PhaseVector], name: str = "bytes_per_rank") -> float | None:
    """How far the members typically are from their common trend of a descriptor.

    The trend is a power law over the rank counts (Theil-Sen in log-log, as in
    the matcher). The distance is the root mean square over all members, as a
    natural logarithm: 0.25 means a factor of e^0.25 = 1.28. None if the
    members cover fewer than MIN_TREND_RANKS rank counts. It does not tell which
    member is wrong, as a wrong one also bends the trend.
    """
    points = [(v.ranks, v.as_dict().get(name, np.nan)) for v in members]
    points = [(r, y) for r, y in points if np.isfinite(y) and y > 0]
    if len({r for r, _ in points}) < MIN_TREND_RANKS:
        return None
    log_r = np.log([r for r, _ in points])
    log_y = np.log([y for _, y in points])
    slope, intercept, *_ = theilslopes(log_y, log_r)
    off = log_y - (intercept + slope * log_r)
    return float(np.sqrt(np.mean(off**2)))


def holdout_error(
    members: list[PhaseVector], allow_negative_exponents: bool = False
) -> tuple[list[int], int, float] | None:
    """Fit the period without the largest rank count and predict it.

    The error is relative to the period FTIO detected, not to the true one.
    Returns (fitted rank counts, predicted rank count, relative error), or
    None if there are fewer than MIN_HOLDOUT_RANKS rank counts.
    """
    periods = defaultdict(list)
    for v in members:
        if np.isfinite(v.period) and v.period > 0:
            periods[v.ranks].append(v.period)
    if len(periods) < MIN_HOLDOUT_RANKS:
        return None
    *fitted, largest = sorted(periods)
    records = [Record(r, "family", "Time (s)", y) for r in fitted for y in periods[r]]
    with warnings.catch_warnings():  # Extra-P warns below 5 rank counts
        warnings.simplefilter("ignore", UserWarning)
        models = fit_models(build_experiment(records), allow_negative_exponents)
    (model,) = models.values()
    measured = float(np.mean(periods[largest]))
    predicted = float(model.hypothesis.function.evaluate(largest))
    return fitted, largest, abs(predicted / measured - 1)
