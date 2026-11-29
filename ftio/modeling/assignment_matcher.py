"""
AssignmentMatcher: group phases of several runs into phase families by solving
an assignment problem (Hungarian algorithm) between a run's phases and the
known families.

Unlike AlignmentMatcher, the order of phases is not used: any phase may join
any family, but each family takes at most one phase per run. A phase that fits
no family better than the threshold starts a new one, and a family that gets
no phase is simply not seen in this run. With recurrences=True, a phase that
repeats an earlier phase of its run (PhaseVector.same_as, A ... A) is not
assigned itself but joins that phase's family, so the limit of one phase per
family and run applies to first visits only.

With run_shift=True, a run whose phases cannot all be placed without a new
family is compared again with its periods divided by one common factor (one
factor for the whole run, e.g. strong scaling between distant rank counts:
2 -> 32 ranks shrinks every period ~10x). The factor with the lowest total
cost wins. It applies only to families with fewer than MIN_TREND_RANKS rank
counts; the others follow their own period trend.

A family is compared through a reference built from all its members, per
descriptor: shares that do not change with the rank count (e.g. read_fraction,
or relative_volume, a share of the run) take the median, so one bad member
does not move it; rank-dependent ones (e.g. bytes_per_rank, total_bytes)
follow a robust power-law trend (Theil-Sen in log-log), evaluated at the new
phase's rank count.

Author: Albani Alvarado Mauriello
Copyright (c) 2024-2026 TU Darmstadt, Germany
Date: November 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/FTIO/blob/main/LICENSE
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import theilslopes

from ftio.modeling.phase_matcher import (
    FEATURES,  # default descriptors, shared with AlignmentMatcher
    MIN_TREND_RANKS,
    NEW_FAMILY,
    NEW_RANKS,
    RANK_DEPENDENT,
    SAME_RANKS,
    Match,
    PhaseFamily,
    PhaseMatcher,
    phase_distance,
)
from ftio.modeling.phase_vector import PhaseVector


def median_of(points: list[tuple[int, float]]) -> float:
    """Median of a descriptor over (ranks, value) points (NaN skipped)."""
    values = [y for _, y in points if np.isfinite(y)]
    return float(np.median(values)) if values else np.nan


def trend_at(points: list[tuple[int, float]], at: int) -> float:
    """Fit value = c * ranks^b over (ranks, value) points and evaluate it at `at`.

    The fit is Theil-Sen in log-log: the slope is the median of all pairwise
    slopes, so one bad point barely moves it (unlike least squares, where the
    point at the largest rank count dominates an extrapolation). If the slope's
    confidence interval includes 0, the values are flat within their noise (e.g.
    phase boundaries that move between runs), and their median is returned
    instead of a trend. Only positive values are used; NaN if they cover fewer
    than MIN_TREND_RANKS rank counts.
    """
    pts = [(r, y) for r, y in points if np.isfinite(y) and y > 0]
    if len({r for r, _ in pts}) < MIN_TREND_RANKS:
        return np.nan
    log_r = np.log([r for r, _ in pts])
    log_y = np.log([y for _, y in pts])
    slope, intercept, low, high = theilslopes(log_y, log_r)
    if low <= 0 <= high:  # no clear trend
        return float(np.exp(np.median(log_y)))
    return float(np.exp(intercept + slope * np.log(at)))


class AssignmentMatcher(PhaseMatcher):
    """Matches a run by a one-to-one assignment of its phases to known families."""

    def __init__(
        self,
        threshold: float = 0.5,
        features: dict = FEATURES,
        recurrences: bool = False,
        run_shift: bool = False,
    ):
        super().__init__(threshold)
        self.features = features
        # follow PhaseVector.same_as: a phase that repeats an earlier phase of
        # its run joins that phase's family instead of being assigned itself
        self.recurrences = recurrences
        # compare a run's periods after one common factor if needed (see module doc)
        self.run_shift = run_shift

    def _reference(self, fam: PhaseFamily, ranks: int) -> dict:
        """Descriptors the family is expected to have at `ranks`.

        Scale-invariant descriptors: median over all members. Rank-dependent
        ones (RANK_DEPENDENT): Theil-Sen trend evaluated at `ranks`; with fewer
        than MIN_TREND_RANKS rank counts, the member at the closest rank count,
        as a median would mix values from different scales.
        """
        members = [(m.ranks, m.as_dict()) for m in fam.members]
        nearest = min(members, key=lambda m: abs(np.log(m[0] / ranks)))[1]
        ref = {}
        for name in self.features:
            points = [(r, d.get(name, np.nan)) for r, d in members]
            if name in RANK_DEPENDENT:
                value = trend_at(points, ranks)
                ref[name] = value if np.isfinite(value) else nearest.get(name, np.nan)
            else:
                ref[name] = median_of(points)
        return ref

    def cost_matrix(self, run: list[PhaseVector], fids: list[int]) -> np.ndarray:
        """phases x (families + one "new family" slot per phase).

        The slots cost the threshold, so a phase joins a family only if that is
        cheaper overall than starting a new one. They also keep the assignment
        feasible when a distance is inf (no common descriptor).
        Each phase is compared at its own rank count (malleability).
        With run_shift, see _shifted_costs.
        """
        refs = [[self._reference(self.families[f], v.ranks) for f in fids] for v in run]
        cost = self._costs(run, fids, refs, 0.0)
        return self._shifted_costs(run, fids, refs, cost) if self.run_shift else cost

    def _costs(self, run, fids, refs, shift: float) -> np.ndarray:
        """Cost matrix with the periods divided by exp(shift) for _needs_shift families."""
        cost = np.full((len(run), len(fids) + len(run)), self.threshold)
        for i, v in enumerate(run):
            p = v.as_dict()
            for j, f in enumerate(fids):
                q = p
                if shift and self._needs_shift(f) and p.get("period", 0) > 0:
                    q = dict(p, period=p["period"] / np.exp(shift))
                cost[i, j] = phase_distance(q, refs[i][j], self.features)
        return cost

    def _needs_shift(self, fid: int) -> bool:
        """A family without its own period trend yet."""
        return len(self.families[fid].ranks) < MIN_TREND_RANKS

    def _shifted_costs(self, run, fids, refs, cost0: np.ndarray) -> np.ndarray:
        """The cost matrix under the common period factor with the lowest total cost.

        Searched only if the unshifted assignment needs a new family (otherwise
        the run is explained as it is), and only with 2+ phases (one phase can
        be shifted onto any family). Candidates: log(period_i / expected_ij)
        for every phase i and shiftable family j; ties keep the smaller factor.
        """
        rows, cols = linear_sum_assignment(cost0)
        if not fids or len(run) < 2 or "period" not in self.features:
            return cost0
        if (cols < len(fids)).all():  # every phase found a family
            return cost0
        candidates = set()
        for i, v in enumerate(run):
            a = v.as_dict().get("period", np.nan)
            for j, f in enumerate(fids):
                b = refs[i][j].get("period", np.nan)
                if self._needs_shift(f) and a > 0 and b > 0:
                    candidates.add(float(np.log(a / b)))
        best, best_total = cost0, cost0[rows, cols].sum()
        for s in sorted(candidates, key=abs):
            cost = self._costs(run, fids, refs, s)
            r, c = linear_sum_assignment(cost)
            if cost[r, c].sum() < best_total:
                best, best_total = cost, cost[r, c].sum()
        return best

    def match_run(self, run: list[PhaseVector]) -> list[Match]:
        """Assign the run's phases to the known families, then add them.

        With recurrences, only first visits are assigned (at most one per
        family, as before); a repeat (same_as set) joins the family of the
        phase it repeats, at the cost of its distance to that phase.
        """
        is_repeat = [self.recurrences and v.same_as is not None for v in run]
        repeats = [v for v, r in zip(run, is_repeat, strict=True) if r]
        assigned = [v for v, r in zip(run, is_repeat, strict=True) if not r]
        fids = list(self.families)  # fixed before this run adds new families
        cost = self.cost_matrix(assigned, fids)
        rows, cols = linear_sum_assignment(cost)  # rows come back sorted

        found = {}  # phase_id -> Match
        for i, j in zip(rows, cols, strict=True):
            v = assigned[i]
            if j < len(fids):
                fid = fids[j]
                case = SAME_RANKS if v.ranks in self.families[fid].ranks else NEW_RANKS
            else:  # "new family" slot
                fid = len(self.families)
                self.families[fid] = PhaseFamily(fid)
                case = NEW_FAMILY
            self.families[fid].members.append(v)
            found[v.phase_id] = Match(v, fid, case, float(cost[i, j]))
        for v in repeats:  # in run order, so a repeat's first visit is known
            first = found[v.same_as].phase
            fid = found[v.same_as].family_id
            cost = phase_distance(v.as_dict(), first.as_dict(), self.features)
            self.families[fid].members.append(v)
            found[v.phase_id] = Match(v, fid, SAME_RANKS, float(cost))
        return [found[v.phase_id] for v in run]
