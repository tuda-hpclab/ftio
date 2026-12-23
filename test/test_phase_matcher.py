"""
Tests for matching phases across runs (PhaseMatcher, AlignmentMatcher,
AssignmentMatcher) and for choosing the descriptors they compare.

Author: Albani Alvarado Mauriello
Copyright (c) 2024-2026 TU Darmstadt, Germany
Date: November 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/FTIO/blob/main/LICENSE
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ftio.modeling.alignment_matcher import (
    AlignmentMatcher,
    align,
    power_law_at,
)
from ftio.modeling.assignment_matcher import (
    AssignmentMatcher,
    local_trend_at,
    trend_at,
)
from ftio.modeling.phase_matcher import (
    CLEAN,
    DESCRIPTOR_KINDS,
    FEATURES,
    NEW_FAMILY,
    NEW_RANKS,
    NOT_CLEAN,
    SAME_RANKS,
    PhaseFamily,
    PhaseMatcher,
    parse_features,
    phase_distance,
)
from ftio.modeling.phase_vector import (
    FTIO_ARGS,
    IOMode,
    PhaseVector,
    RunContext,
    _automaton,
    from_automaton,
    label_recurrences,
    request_size_in,
)
from ftio.parse.args import parse_args
from ftio.parse.extract import _rank_requests


def make_run(ranks: int, phases: list[tuple[float, float]]) -> list[PhaseVector]:
    """Run of back-to-back phases, given as (duration, period); no I/O."""
    vectors, t = [], 0.0
    for i, (duration, period) in enumerate(phases):
        vectors.append(PhaseVector(i, ranks, t, t + duration, period, n_windows=1))
        t += duration
    run = RunContext(
        run_id=f"p{ranks}",
        duration=t,
        n_phases=len(phases),
        min_period=min(p for _, p in phases),
    )
    for v in vectors:
        v.run = run
    return vectors


# relative durations 0.2, 0.5, 0.3; period ratios 1, 4, 2
BASE = [(2.0, 1.0), (5.0, 4.0), (3.0, 2.0)]


def family_of(matches) -> list[int]:
    return [m.family_id for m in matches]


# the former defaults: the runs above have no I/O, only durations and periods,
# so the tests of the matching mechanics compare these
TIME_FEATURES = {
    "period_ratio": ("log", 1.0),
    "relative_duration": ("lin", 1.0),
    "relative_volume": ("lin", 1.0),
    "read_fraction": ("lin", 1.0),
    "relative_position": ("lin", 0.5),
}


def test_align_worked_example():
    """The example from the design discussion: the middle family is a gap."""
    ref = [{"relative_duration": d} for d in (0.2, 0.5, 0.3)]
    run = [{"relative_duration": d} for d in (0.25, 0.35)]
    dist = np.array([[phase_distance(r, q, TIME_FEATURES) for q in run] for r in ref])
    pairs = align(dist, gap=0.1)
    assert [(i, j) for i, j, _ in pairs] == [(0, 0), (1, None), (2, 1)]
    assert [c for _, _, c in pairs] == pytest.approx([0.05, 0.1, 0.05])


def test_same_phases_as_position_baseline():
    """With the same phases in every run, alignment agrees with matching by index."""
    runs = [make_run(4, BASE), make_run(8, [(d, 2 * p) for d, p in BASE])]
    position, alignment = PhaseMatcher(), AlignmentMatcher(features=TIME_FEATURES)
    for run in runs:
        assert family_of(alignment.match_run(run)) == family_of(position.match_run(run))


def test_missing_phase_is_gap():
    """A phase missing in a run leaves its family without a new member."""
    matcher = AlignmentMatcher(features=TIME_FEATURES)
    matcher.match_run(make_run(4, BASE))
    matches = matcher.match_run(make_run(8, [BASE[0], BASE[2]]))
    assert family_of(matches) == [0, 2]
    assert all(m.case == NEW_RANKS for m in matches)
    assert matcher.families[1].ranks == {4}
    assert matcher.order == [0, 1, 2]  # family 1 kept for later runs


def test_extra_phase_is_new_family():
    """A phase unlike every family starts a new one, the rest still match."""
    matcher = AlignmentMatcher(features=TIME_FEATURES)
    matcher.match_run(make_run(4, BASE))
    matches = matcher.match_run(make_run(8, [*BASE, (0.5, 50.0)]))
    assert family_of(matches) == [0, 1, 2, 3]
    assert [m.case for m in matches] == [NEW_RANKS] * 3 + [NEW_FAMILY]
    assert matcher.order == [0, 1, 2, 3]


def test_distance_skips_missing_descriptors():
    """NaN descriptors (e.g. no I/O loaded) are skipped, not propagated."""
    a = {"relative_duration": 0.2, "read_fraction": np.nan}
    b = {"relative_duration": 0.3, "read_fraction": 0.5}
    assert phase_distance(a, b, TIME_FEATURES) == pytest.approx(0.1)
    assert phase_distance({"read_fraction": np.nan}, b, TIME_FEATURES) == np.inf


def growing_run(ranks: int) -> list[PhaseVector]:
    """Two phases; the first takes 0.05 * sqrt(ranks) of the run, so it drifts."""
    first = 10 * 0.05 * ranks**0.5
    return make_run(ranks, [(first, 1.0), (10 - first, 2.0)])


def test_power_law_at():
    """A power law is recovered exactly; too few rank counts give NaN."""
    points = [(r, 0.05 * r**0.5) for r in (4, 8, 16)]
    assert power_law_at(points, 128) == pytest.approx(0.05 * 128**0.5)
    assert np.isnan(power_law_at(points[:2], 128))
    assert np.isnan(power_law_at([(4, 0.0), (8, 0.0), (16, 0.0)], 128))


@pytest.mark.parametrize(
    ("trend", "families", "case"),
    [(False, [2, 3], NEW_FAMILY), (True, [0, 1], NEW_RANKS)],
)
def test_trend_follows_drift(trend, families, case):
    """Far beyond the observed rank counts, only the trend still matches."""
    matcher = AlignmentMatcher(threshold=0.12, trend=trend, features=TIME_FEATURES)
    for ranks in (4, 8, 16):
        matcher.match_run(growing_run(ranks))
    matches = matcher.match_run(growing_run(128))
    assert family_of(matches) == families
    assert all(m.case == case for m in matches)


def test_no_trend_inside_observed_ranks():
    """Between observed rank counts, the closest member is used as is."""
    matcher = AlignmentMatcher(features=TIME_FEATURES)
    for ranks in (4, 8, 32):
        matcher.match_run(growing_run(ranks))
    fam = matcher.families[0]
    closest = next(m for m in fam.members if m.ranks == 8)
    assert matcher._reference(fam, 16) == closest.as_dict()


def test_malleable_run_uses_phase_ranks():
    """Rank counts that change within a run are taken per phase, not per run."""

    def malleable(ranks: list[int]) -> list[PhaseVector]:
        run = make_run(ranks[0], BASE)
        for v, r in zip(run, ranks, strict=True):
            v.ranks = r
        return run

    matcher = AlignmentMatcher(features=TIME_FEATURES)
    matcher.match_run(malleable([2, 4, 2]))
    matches = matcher.match_run(malleable([4, 8, 4]))
    assert family_of(matches) == [0, 1, 2]
    # family 1 was seen at 4 ranks only, so its phase at 8 ranks is new
    assert [m.case for m in matches] == [NEW_RANKS] * 3


def test_parse_features():
    """Names get their comparison from DESCRIPTOR_KINDS, weights default to 1."""
    assert parse_features(["period_ratio", "relative_position:0.5"]) == {
        "period_ratio": ("log", 1.0),
        "relative_position": ("lin", 0.5),
    }


@pytest.mark.parametrize(
    "specs",
    [
        ["no_such_descriptor"],
        ["read_fraction:0"],
        ["read_fraction:-1"],
        ["read_fraction:x"],
        ["read_fraction:nan"],
        ["read_fraction", "read_fraction:2"],
    ],
)
def test_parse_features_rejects(specs):
    """Unknown or repeated descriptors and weights that are not > 0."""
    with pytest.raises(ValueError):
        parse_features(specs)


def test_default_features():
    """Both matchers compare only the I/O-volume descriptors unless told otherwise."""
    for matcher in (AlignmentMatcher(), AssignmentMatcher()):
        assert set(matcher.features) == {
            "read_fraction",
            "relative_volume",
            "bytes_per_rank",
        }
        assert set(matcher.features) <= set(DESCRIPTOR_KINDS)


def test_default_features_are_clean():
    """The defaults are clean, and every descriptor is clean or not, never both."""
    assert set(FEATURES) <= CLEAN
    assert not CLEAN & set(NOT_CLEAN)
    assert CLEAN | set(NOT_CLEAN) == set(DESCRIPTOR_KINDS)


@pytest.mark.parametrize("matcher_class", [AlignmentMatcher, AssignmentMatcher])
def test_features_select_descriptors(matcher_class):
    """Only the chosen descriptors count: the same phases with other periods
    are a new family by period_ratio, but match by relative_duration alone."""
    other_periods = [(d, 8 * p if i == 1 else p) for i, (d, p) in enumerate(BASE)]
    families = {}
    for name in ("period_ratio", "relative_duration"):
        matcher = matcher_class(features=parse_features([name]))
        matcher.match_run(make_run(4, BASE))
        families[name] = family_of(matcher.match_run(make_run(4, other_periods)))
    assert families["relative_duration"] == [0, 1, 2]
    assert families["period_ratio"][1] == 3  # phase 1 no longer fits family 1


def io_phase(ranks: int, period: float, read: float, write: float) -> PhaseVector:
    """One phase of 10 s, alone in its run, with the given I/O."""
    v = PhaseVector(0, ranks, 0.0, 10.0, period, n_windows=1, io=IOMode(read, write))
    v.run = RunContext(duration=10.0, total_bytes=read + write, min_period=period)
    return v


def family(members: list[PhaseVector]) -> PhaseFamily:
    return PhaseFamily(0, members)


def test_reference_median_ignores_bad_member():
    """Scale-invariant descriptors take the median: one bad member does not count."""
    fractions = {2: 0.5, 4: 0.5, 8: 0.9, 16: 0.5, 32: 0.5}  # 8 ranks is off
    members = [io_phase(r, 1.0, f, 1 - f) for r, f in fractions.items()]
    matcher = AssignmentMatcher(features=parse_features(["read_fraction"]))
    assert matcher._reference(family(members), 64)["read_fraction"] == 0.5


def test_trend_at_recovers_power_law_despite_bad_point():
    """Theil-Sen in log-log: exact on a power law, even if the largest rank is off."""
    points = [(r, 2.0 * r**0.5) for r in (2, 4, 8, 16, 32)]
    assert trend_at(points, 64) == pytest.approx(2.0 * 64**0.5)
    points[-1] = (32, 10 * points[-1][1])  # bad point at the largest rank count
    assert trend_at(points, 64) == pytest.approx(2.0 * 64**0.5)
    assert np.isnan(trend_at(points[:2], 64))  # too few rank counts


def test_trend_at_flat_within_noise_is_median():
    """Values that only jump with the phase boundaries give their median, not a trend."""
    points = [(2, 10.7), (4, 7.5), (8, 10.7), (16, 7.5), (32, 7.5)]
    assert trend_at(points, 64) == pytest.approx(7.5)


def test_reference_rank_dependent_follows_trend():
    """Rank-dependent descriptors are extrapolated to the new rank count; with
    too few rank counts, the closest member is used instead."""
    members = [io_phase(r, 2.0 * r**0.5, 0.0, 1.0) for r in (2, 4, 8, 16)]
    matcher = AssignmentMatcher(features=parse_features(["period"]))
    ref = matcher._reference(family(members), 64)
    assert ref["period"] == pytest.approx(2.0 * 64**0.5)
    ref = matcher._reference(family(members[:2]), 64)
    assert ref["period"] == members[1].period  # 4 ranks is closest to 64


PERIOD = {"period": ("log", 1.0)}


def strong(p: float) -> float:
    """Strong scaling that flattens: compute shrinks as 1/p, a fixed part stays."""
    return 2.0 + 60.0 / p


def test_local_trend_follows_flattening_curve():
    """On a + b/p, the power law through the 2 nearest rank counts extrapolates
    much closer than one power law over all of them."""
    points = [(r, strong(r)) for r in (2, 4, 8, 16, 32)]
    err_local = abs(np.log(local_trend_at(points, 64) / strong(64)))
    err_global = abs(np.log(trend_at(points, 64) / strong(64)))
    assert err_local < err_global / 3  # 0.12 vs 0.43 in log
    assert local_trend_at(points[:2], 8) == pytest.approx(strong(4) ** 2 / strong(2))
    assert np.isnan(local_trend_at(points[:1], 8))  # one rank count: no slope


def test_reference_local_trend_needs_two_rank_counts():
    """trend="local" extrapolates from 2 rank counts, where "global" still
    takes the nearest member; unknown names are rejected."""
    members = [io_phase(r, strong(r), 0.0, 1.0) for r in (2, 4)]
    ref_global = AssignmentMatcher(features=PERIOD)._reference(family(members), 64)
    ref_local = AssignmentMatcher(features=PERIOD, trend="local")._reference(
        family(members), 64
    )
    assert ref_global["period"] == strong(4)
    assert ref_local["period"] == pytest.approx(
        local_trend_at([(2, strong(2)), (4, strong(4))], 64)
    )
    with pytest.raises(ValueError):
        AssignmentMatcher(trend="spline")


def test_volume_per_period():
    """Bytes per I/O burst: total bytes / number of periods in the phase."""
    v = io_phase(4, 2.0, 30.0, 70.0)  # 100 bytes in 10 s, 5 periods
    assert v.volume_per_period == pytest.approx(20.0)
    assert v.as_dict()["volume_per_period"] == pytest.approx(20.0)


def test_n_bursts():
    """Periods in the phase: duration / period; NaN without a period."""
    assert io_phase(4, 2.0, 0.0, 1.0).n_bursts == pytest.approx(5.0)  # 10 s / 2 s
    assert np.isnan(io_phase(4, 0.0, 0.0, 1.0).n_bursts)


# ---------------------------------------------------------------------------
# request_size: median bytes of one I/O call in the phase
# ---------------------------------------------------------------------------
REQUESTS = {  # (midpoint time, bytes) per I/O mode
    "write": [(np.array([1.0, 2.0, 3.0, 12.0]), np.array([7.0, 7.0, 50.0, 28.0]))],
    "read": [(np.array([4.0, 15.0]), np.array([7.0, 28.0]))],
}


def test_request_size_in_is_median_over_modes():
    """Requests are taken by their midpoint, reads and writes together; the
    median ignores the one large call (50) among the 7-byte ones."""
    assert request_size_in(REQUESTS, 0.0, 10.0) == 7.0
    assert request_size_in(REQUESTS, 10.0, 20.0) == 28.0
    assert request_size_in(REQUESTS, 3.0, 3.5) == 50.0  # [start, end)
    assert np.isnan(request_size_in(REQUESTS, 20.0, 30.0))  # no request
    assert np.isnan(request_size_in(None, 0.0, 10.0))  # no rank-level data


def test_from_automaton_sets_request_size():
    """Each phase gets the median of the requests inside its interval, and
    as_dict passes it on; without requests it is NaN."""
    window = SimpleNamespace(dominant_freq=[0.5])
    states = [
        SimpleNamespace(
            ranks=4, entry_time=0.0, exit_time=10.0, period=2.0, predictions=[window]
        ),
        SimpleNamespace(
            ranks=4, entry_time=10.0, exit_time=np.nan, period=2.0, predictions=[window]
        ),
    ]
    aut = SimpleNamespace(states=states)
    signals = {"write": [(np.array([0.0, 20.0]), np.array([1.0, 1.0]))]}
    vectors = from_automaton(aut, 0.0, 20.0, signals, requests=REQUESTS)
    assert [v.io.request_size for v in vectors] == [7.0, 28.0]
    assert vectors[1].as_dict()["request_size"] == 28.0
    vectors = from_automaton(aut, 0.0, 20.0, signals)
    assert all(np.isnan(v.io.request_size) for v in vectors)


def test_rank_requests_from_rank_level_frame():
    """bytes = b_rank_sum x duration at the entry's midpoint, per file; entries
    without times (compatibility mode, all zero) and missing columns give nothing."""
    df2 = pd.DataFrame(
        {
            "b_rank_sum": [2.0, 4.0, 3.0, 5.0],
            "b_rank_avr": [1.0, 1.0, 1.0, 1.0],
            "t_rank_s": [0.0, 10.0, 0.0, 0.0],
            "t_rank_e": [2.0, 12.0, 0.0, 1.0],
            "file_index": [0, 0, 0, 1],
        }
    )
    out = _rank_requests(df2, 0)
    assert out["request_time"].tolist() == [1.0, 11.0]
    assert out["request_bytes"].tolist() == [4.0, 8.0]
    out = _rank_requests(df2.drop(columns="b_rank_sum"), 1)  # falls back to avr
    assert out["request_bytes"].tolist() == [1.0]
    out = _rank_requests(df2.drop(columns=["t_rank_s"]), 0)
    assert len(out["request_time"]) == 0 and len(out["request_bytes"]) == 0


# ---------------------------------------------------------------------------
# recurrences: the same phase twice in one run (A ... A)
# ---------------------------------------------------------------------------
def labeled_run(ranks: int, phases: list[tuple[float, float]]) -> list[PhaseVector]:
    run = make_run(ranks, phases)
    label_recurrences(run)
    return run


def test_label_recurrences_links_repeat_to_first_visit():
    """ABAC: the second A repeats the first, nothing else is linked."""
    run = labeled_run(4, [(2.0, 1.0), (5.0, 4.0), (3.0, 1.05), (4.0, 9.0)])
    assert [v.same_as for v in run] == [None, None, 0, None]


def test_label_recurrences_ignores_other_rank_counts():
    """The same period at another rank count is left to the cross-run matchers."""
    run = make_run(4, [(2.0, 1.0), (5.0, 4.0), (3.0, 1.0)])
    run[2].ranks = 8
    label_recurrences(run)
    assert [v.same_as for v in run] == [None, None, None]


def test_label_recurrences_rejects_half_period():
    """A phase measured at half its period (4.77 s vs. 3.46 s, ratio 1.38) is
    not linked at the default ratio, but would be at the transition threshold."""
    run = labeled_run(2, [(2.0, 3.46), (2.0, 9.5), (2.0, 4.77)])
    assert [v.same_as for v in run] == [None, None, None]
    label_recurrences(run, ratio=1.5)
    assert run[2].same_as == 0


def test_label_recurrences_third_visit_links_to_first():
    """A B A B A: every later A points to the first A, not to the one before."""
    run = labeled_run(4, [(1.0, 1.0), (1.0, 4.0)] * 2 + [(1.0, 1.0)])
    assert [v.same_as for v in run] == [None, None, 0, 1, 0]


ABA = [(2.0, 1.0), (5.0, 4.0), (3.0, 1.0)]
PERIOD_RATIO = {"period_ratio": ("log", 1.0)}


@pytest.mark.parametrize(
    ("recurrences", "families"),
    [(False, [[0, 1, 2], [0, 1, 2]]), (True, [[0, 1, 0], [0, 1, 0]])],
)
def test_assignment_recurrences(recurrences, families):
    """Without recurrences, the second A needs a family of its own (one phase
    per family and run); with them, it joins the first A's family."""
    matcher = AssignmentMatcher(features=PERIOD_RATIO, recurrences=recurrences)
    runs = [labeled_run(4, ABA), labeled_run(8, [(d, 2 * p) for d, p in ABA])]
    assert [family_of(matcher.match_run(run)) for run in runs] == families


def test_assignment_recurrence_case_and_cost():
    """A repeat is SAME_RANKS (its first visit is already in the family) and
    costs its distance to that first visit."""
    matcher = AssignmentMatcher(features=PERIOD_RATIO, recurrences=True)
    matcher.match_run(labeled_run(4, ABA))
    run = labeled_run(8, [(2.0, 2.0), (5.0, 8.0), (3.0, 2.2)])
    matches = matcher.match_run(run)
    assert [m.case for m in matches] == [NEW_RANKS, NEW_RANKS, SAME_RANKS]
    assert matches[2].cost == pytest.approx(abs(np.log(2.2 / 2.0)))


# ---------------------------------------------------------------------------
# run_shift: one common period factor for a run (strong scaling, rank gaps)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("run_shift", "families"),
    [(False, [[0, 1], [2, 3]]), (True, [[0, 1], [0, 1]])],
)
def test_run_shift_strong_scaling_gap(run_shift, families):
    """2 -> 32 ranks, strong scaling: every period is ~10x shorter. Without a
    trend (one rank count seen), only the common factor finds A and B again."""
    matcher = AssignmentMatcher(features=PERIOD, run_shift=run_shift)
    runs = [
        make_run(2, [(10.0, 26.0), (10.0, 72.0)]),
        make_run(32, [(1.0, 2.6), (1.0, 7.2)]),
    ]
    assert [family_of(matcher.match_run(run)) for run in runs] == families


def test_run_shift_leaves_matching_run_alone():
    """Weak scaling: the run matches without a shift, so nothing changes."""
    runs = [
        make_run(2, [(10.0, 3.4), (10.0, 9.3)]),
        make_run(32, [(10.0, 4.4), (10.0, 12.5)]),
    ]
    results = []
    for run_shift in (False, True):
        matcher = AssignmentMatcher(features=PERIOD, run_shift=run_shift)
        matches = [matcher.match_run(run) for run in runs]
        results.append([[(m.family_id, round(m.cost, 9)) for m in ms] for ms in matches])
    assert results[0] == results[1]
    assert [f for f, _ in results[1][1]] == [0, 1]


def test_run_shift_follows_trend_choice():
    """run_shift shifts only families without their own trend: 2 rank counts
    are not enough for "global", but are for "local"."""
    for trend, needs in (("global", True), ("local", False)):
        matcher = AssignmentMatcher(features=PERIOD, run_shift=True, trend=trend)
        matcher.match_run(make_run(2, [(10.0, 26.0), (10.0, 72.0)]))
        matcher.match_run(make_run(4, [(10.0, 13.5), (10.0, 37.0)]))
        assert matcher._needs_shift(0) is needs


def test_run_shift_needs_two_phases():
    """One phase could be shifted onto any family, so it gets no shift."""
    matcher = AssignmentMatcher(features=PERIOD, run_shift=True)
    matcher.match_run(make_run(2, [(10.0, 26.0), (10.0, 72.0)]))
    matches = matcher.match_run(make_run(32, [(1.0, 2.6)]))
    assert [m.case for m in matches] == [NEW_FAMILY]


@pytest.mark.parametrize(
    "extra, boundary", [([], "start"), (["--pa-boundary", "centre"], "centre")]
)
def test_phase_vectors_automaton_uses_pa_boundary(extra, boundary):
    # phase_vectors() builds its automaton like `ftio --phase-automaton`: offline
    # boundaries follow --pa-boundary (default start), and the other --pa-*
    # options still arrive
    args = parse_args([*FTIO_ARGS, "--pa-method", "none", *extra], "ftio")
    aut = _automaton(args)
    assert aut.boundary == boundary
    assert aut.period_ratio_threshold == 2.5
    assert aut.volume_ratio_threshold == 2.5
    assert aut.method is None
