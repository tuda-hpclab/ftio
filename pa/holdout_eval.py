"""Leave-one-out evaluation of the phase matchers without circular matching.

Per synthetic dataset the largest run is held out, the others are training
runs. FTIO options: BASE_ARGS plus the window in STFT_WINDOW.
Matchers: alignment, assignment, assignment + recurrences.
Features: "clean" (read_fraction, relative_volume, bytes_per_rank) and
"rf+rv+period".

How a held-out phase gets its family:
  own      matched with the trained features, as phase_model does. CIRCULAR
           with rf+rv+period: the held-out period picks the family whose
           period prediction it is scored on.
  clean    families trained with the given features, held-out run matched
           with the clean features only. Never circular.
  oracle   families = truth labels; model quality alone.

Truth label: majority truth phase over the centres of the phase's STFT
windows (time only). Labels are paired one-to-one with families
(common.homes); a held-out phase is correct if it lands in its label's family.

Prediction: one Extra-P period model per family, evaluated at the held-out
rank count. Error = (predicted - true period) / true period.

Usage: python pa/holdout_eval.py > pa/holdout_eval.out
"""

import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np
from common import ROOT, find_trace, homes, quiet  # pa/ is on sys.path

from ftio.modeling.alignment_matcher import AlignmentMatcher
from ftio.modeling.assignment_matcher import AssignmentMatcher
from ftio.modeling.phase_matcher import FEATURES, NEW_FAMILY, parse_features
from ftio.modeling.phase_vector import phase_vectors
from ftio.parse.ftio_to_extrap import build_experiment, fit_models
from ftio.parse.record import Record

BASE_ARGS = ["-e", "no", "-tr", "stft", "--pa-period-ratio", "1.5", "--pa-method", "none"]

# STFT window per dataset, set by hand; all others use FTIO's automatic window
STFT_WINDOW = {
    "synthetic_3states_reordered_diff": "150s",
    "synthetic_3states_reordered_diff_iter": "200s",
    "synthetic_3states_reordered_same": "150s",
    "synthetic_3states_reordered_same_iter": "200s",
    "synthetic_3states_repeated": "150s",
    "synthetic_3states_weak_malleable": "150s",
    "synthetic_3states_weak_mixrw_iter": "200s",
    "synthetic_3states_weak_mixrw_v2": "200s",
}

FEATURE_SETS = {
    "clean": FEATURES,
    "rf+rv+period": parse_features(["read_fraction", "relative_volume", "period"]),
}
MATCHERS = {
    "alignment": lambda f: AlignmentMatcher(features=f),
    "assignment": lambda f: AssignmentMatcher(features=f),
    "assignment+rec": lambda f: AssignmentMatcher(features=f, recurrences=True),
}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def ftio_options(ds: str) -> tuple[list[str], bool]:
    """FTIO arguments of a dataset, and whether its period models may decrease."""
    window = ["--stft_window", STFT_WINDOW[ds]] if ds in STFT_WINDOW else []
    return BASE_ARGS + window, "strong" in ds


def truth_label(v, truth) -> tuple[str, float]:
    """Majority truth phase over the centers of the phase's STFT windows, and its share."""
    windows = v.state.predictions if v.state is not None else []
    centers = [0.5 * (w.t_start + w.t_end) for w in windows] or [0.5 * (v.start + v.end)]
    names = []
    for c in centers:
        active = [ph["phase"] for ph in truth if ph["start"] <= c < ph["end"]]
        names.append(active[0] if active else truth[-1]["phase"])
    name, n = Counter(names).most_common(1)[0]
    return name, n / len(names)


def load(ds: str):
    """[(ranks, [(PhaseVector, label, purity)], {label: truth period})] sorted by ranks."""
    args, _ = ftio_options(ds)
    runs = []
    for tf in glob.glob(f"{ROOT}/{ds}_truth/*.json"):
        p = os.path.basename(tf)[:-5]
        trace = find_trace(f"{ROOT}/{ds}", p)
        if trace is None:
            continue
        with open(tf) as fh:
            truth = json.load(fh)["phases"]
        with quiet():
            vectors = phase_vectors(trace, args)
        periods = {}
        for ph in truth:  # a phase that recurs keeps its first period
            periods.setdefault(ph["phase"], ph["period"])
        runs.append((int(p), [(v, *truth_label(v, truth)) for v in vectors], periods))
    return sorted(runs, key=lambda r: r[0])


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def period_model(members, neg: bool):
    """Extra-P period model over (ranks, period) points; None if it cannot be fit."""
    if len({r for r, _ in members}) < 2:
        return None
    records = [Record(r, "fam->period", "Time (s)", y) for r, y in members]
    try:
        with quiet():
            models = fit_models(build_experiment(records), neg)
    except Exception:
        return None
    return next(iter(models.values()), None)


def predict(model, ranks):
    return (
        float(model.hypothesis.function.evaluate(ranks)) if model is not None else np.nan
    )


def score_rows(test, family_of, models, labels, periods):
    """Per held-out phase: (label, matched correctly, error vs truth or nan)."""
    rows = []
    for (v, label, _), fid in zip(test, family_of, strict=True):
        ok = labels.get(label) == fid
        pred = predict(models.get(fid), v.ranks)
        err = (pred - periods[label]) / periods[label] if label in periods else np.nan
        rows.append((label, ok, err))
    return rows


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def evaluate(runs, neg):
    train, (test_ranks, test, test_periods) = runs[:-1], runs[-1]
    results = {}

    # oracle: families = truth labels
    groups = defaultdict(list)
    for _ranks, phases, _ in train:
        for v, label, _ in phases:
            groups[label].append((v.ranks, v.period))
    models = {label: period_model(m, neg) for label, m in groups.items()}
    labels = {label: label for label in groups}
    results[("oracle", "-", "-")] = (
        score_rows(test, [label for _, label, _ in test], models, labels, test_periods),
        len(groups),
    )

    for fname, feats in FEATURE_SETS.items():
        for mname, make in MATCHERS.items():
            # with clean features, "clean" would repeat "own"
            for mode in ("own",) if feats is FEATURES else ("own", "clean"):
                matcher = make(feats)
                members = defaultdict(list)  # fid -> [(ranks, label)]
                points = defaultdict(list)  # fid -> [(ranks, period)]
                train_ok = train_n = 0
                with quiet():
                    for _, phases, _ in train:
                        for m, (v, label, _) in zip(
                            matcher.match_run([p[0] for p in phases]), phases, strict=True
                        ):
                            members[m.family_id].append((v.ranks, label))
                            points[m.family_id].append((v.ranks, v.period))
                    labels = homes(
                        {f: [lab for _, lab in ms] for f, ms in members.items()}
                    )
                    for fid, ms in members.items():
                        train_ok += sum(labels.get(label) == fid for _, label in ms)
                        train_n += len(ms)
                    models = {fid: period_model(p, neg) for fid, p in points.items()}
                    if mode == "clean":
                        matcher.features = (
                            FEATURES  # the held-out period cannot choose the family
                        )
                    matches = matcher.match_run([p[0] for p in test])
                family_of = [
                    m.family_id if m.case != NEW_FAMILY else None for m in matches
                ]
                rows = score_rows(test, family_of, models, labels, test_periods)
                results[(fname, mname, mode)] = (
                    rows,
                    len(matcher.families),
                    train_ok,
                    train_n,
                )
    return test_ranks, results


def fmt_err(errs):
    e = [abs(x) for x in errs if np.isfinite(x)]
    return f"{100 * np.median(e):6.1f}%" if e else "     - "


def main():
    datasets = sorted(
        os.path.basename(d)[:-6] for d in glob.glob(f"{ROOT}/synthetic_*_truth")
    )
    total = defaultdict(lambda: [0, 0, [], 0])
    for ds in datasets:
        _, neg = ftio_options(ds)
        runs = load(ds)
        test_ranks, results = evaluate(runs, neg)
        name = ds.replace("synthetic_", "")
        n_test = len(runs[-1][1])
        print(
            f"\n{name}  (train {', '.join(str(r[0]) for r in runs[:-1])}; held out {test_ranks}, "
            f"{n_test} phases: {' '.join(lab for _, lab, _ in runs[-1][1])})"
        )
        print(
            f"  {'features':13} {'matcher':15} {'held-out match':>14} {'train match':>12} {'families':>8} "
            f"{'median |err|':>12}  per phase (err vs truth)"
        )
        for key, res in results.items():
            rows, fams = res[0], res[1]
            ok = sum(r[1] for r in rows)
            per = " ".join(
                f"{lab}:{'ok' if g else 'x'}{(f'{100 * e:+.0f}%' if np.isfinite(e) else ' no model')}"
                for lab, g, e in rows
            )
            train = f"{res[2]}/{res[3]}" if len(res) > 2 else "-"
            fname, mname, mode = key
            label = f"{mname} [{mode}]" if mode != "-" else "oracle"
            circ = "  CIRCULAR" if fname == "rf+rv+period" and mode == "own" else ""
            print(
                f"  {fname:13} {label:22} {ok:>3}/{len(rows):<3} {train:>12} {fams:>8} "
                f"{fmt_err([r[2] for r in rows]):>12}  {per}{circ}"
            )
            t = total[key]
            t[0] += ok
            t[1] += len(rows)
            t[2] += [r[2] for r in rows]
            t[3] += sum(not np.isfinite(r[2]) for r in rows)
    print("\nTotal over all datasets (held-out phases)")
    for (fname, mname, mode), (ok, n, errs, nomodel) in total.items():
        label = f"{mname} [{mode}]" if mode != "-" else "oracle"
        circ = "  CIRCULAR" if fname == "rf+rv+period" and mode == "own" else ""
        print(
            f"  {fname:13} {label:22} matched {ok:3}/{n}  median |err| {fmt_err(errs)}  "
            f"no model {nomodel}{circ}"
        )


if __name__ == "__main__":
    main()
