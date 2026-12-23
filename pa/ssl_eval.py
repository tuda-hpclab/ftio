"""Score phase matching on a phase table for given feature weights.

Per dataset the largest run is held out, as in feature_sweep.py:
  held   held-out phases in the family of their label
  train  training phases in the family of their label
  ARI    adjusted Rand index of families vs labels
  R@1    usable phases whose nearest phase in another run has the same label

Labels are used only here, for scoring.

Usage: python pa/ssl_eval.py [--features read_fraction relative_volume:0.5 period]
                             [--matcher assignment+rec] [--labels vote|index]
"""

import argparse
import json
from collections import defaultdict

import numpy as np
from common import homes, quiet
from holdout_eval import MATCHERS
from sklearn.metrics import adjusted_rand_score

from ftio.modeling.assignment_matcher import AssignmentMatcher
from ftio.modeling.phase_matcher import parse_features, phase_distance

DEFAULT_FEATURES = ["read_fraction", "relative_volume", "period"]


class RowPhase:
    """A table row in the shape the matchers expect from a PhaseVector."""

    def __init__(self, row: dict):
        self.row = row
        self.ranks = row["ranks"]
        self.phase_id = row["phase_id"]
        self.same_as = row["same_as"]

    def as_dict(self) -> dict:
        return self.row  # phase_distance reads only the descriptor keys


def load_runs(path: str, labels: str) -> dict[str, list[tuple[list[RowPhase], list]]]:
    """dataset -> [(phases, labels)] per run, runs sorted by rank count."""
    with open(path) as fh:
        rows = json.load(fh)["rows"]
    by_run = defaultdict(list)
    for r in rows:
        by_run[(r["dataset"], r["run"])].append(r)
    out = defaultdict(list)
    order = sorted(by_run, key=lambda k: (k[0], int(k[1].split("/")[1])))
    for ds, run in order:
        rs = sorted(by_run[(ds, run)], key=lambda r: r["phase_id"])
        out[ds].append(([RowPhase(r) for r in rs], [r[f"label_{labels}"] for r in rs]))
    return out


def score_matching(runs, matcher) -> tuple[int, int, int, int, float]:
    """(held, n_held, train, n_train, ARI) for one dataset, as in feature_sweep."""
    members = defaultdict(list)
    all_fid, all_lab = [], []
    with quiet():
        for phases, labs in runs[:-1]:
            for m, lab in zip(matcher.match_run(phases), labs, strict=True):
                if lab is None:
                    continue
                members[m.family_id].append(lab)
                all_fid.append(m.family_id)
                all_lab.append(lab)
        h = homes(members)
        test_phases, test_labs = runs[-1]
        held = n_held = 0
        for m, lab in zip(matcher.match_run(test_phases), test_labs, strict=True):
            if lab is None:
                continue
            held += h.get(lab) == m.family_id
            n_held += 1
            all_fid.append(m.family_id)
            all_lab.append(lab)
    train = sum(sum(h.get(lab) == f for lab in ms) for f, ms in members.items())
    n_train = sum(len(ms) for ms in members.values())
    return held, n_held, train, n_train, adjusted_rand_score(all_lab, all_fid)


def recall_at_1(runs, features: dict) -> tuple[int, int]:
    """(hits, n): nearest usable phase in another run has the same label."""
    items = [
        (k, p.row, lab)
        for k, (phases, labs) in enumerate(runs)
        for p, lab in zip(phases, labs, strict=True)
        if lab is not None and p.row["usable"]
    ]
    hits = n = 0
    for k, row, lab in items:
        others = [
            (phase_distance(row, r2, features), lab2) for k2, r2, lab2 in items if k2 != k
        ]
        if not others:
            continue
        hits += min(others, key=lambda t: t[0])[1] == lab
        n += 1
    return hits, n


def evaluate(runs, features: dict) -> tuple[np.ndarray, float]:
    """Scores of one dataset: [held, n_held, train, n_train, hits, n] and the ARI."""
    matcher = AssignmentMatcher(features=features, recurrences=True)
    held, n_held, train, n_train, ari = score_matching(runs, matcher)
    hits, n = recall_at_1(runs, features)
    return np.array([held, n_held, train, n_train, hits, n]), ari


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default="pa/phase_table.json")
    parser.add_argument(
        "--features",
        nargs="+",
        default=DEFAULT_FEATURES,
        help="name or name:weight, as phase_model --features",
    )
    parser.add_argument("--matcher", choices=list(MATCHERS), default="assignment+rec")
    parser.add_argument("--labels", choices=["vote", "index"], default="vote")
    a = parser.parse_args()
    features = parse_features(a.features)

    runs_of = load_runs(a.table, a.labels)
    used = " ".join(f"{n}:{w:g}" for n, (_, w) in features.items())
    print(f"matcher {a.matcher}, labels {a.labels}, features {used}")
    print(f"  {'dataset':30} {'held':>6} {'train':>8} {'ARI':>5} {'R@1':>8}")
    tot = np.zeros(6, dtype=int)
    aris = []
    for ds, runs in runs_of.items():
        held, nh, train, nt, ari = score_matching(runs, MATCHERS[a.matcher](features))
        hits, n = recall_at_1(runs, features)
        print(
            f"  {ds.replace('synthetic_', ''):30} {held:>3}/{nh:<2} {train:>4}/{nt:<3} "
            f"{ari:5.2f} {hits:>4}/{n:<3}"
        )
        tot += (held, nh, train, nt, hits, n)
        aris.append(ari)
    h, nh, t, nt, hits, n = tot
    print(
        f"  {'total':30} {h:>3}/{nh:<2} {t:>4}/{nt:<3} {np.mean(aris):5.2f} {hits:>4}/{n:<3}"
    )


if __name__ == "__main__":
    main()
