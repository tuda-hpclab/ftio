"""Add descriptors to the teacher: weights 1, 1, 1 fixed, plus one per --extra.

Pairs come from the teacher (ssl_teacher.teacher_pairs). Each extra weight is
chosen from --levels by InfoNCE; ties go to the smaller total extra weight.
Leave one dataset out, then one final choice on all datasets ("final" in --out).

Usage: python pa/ssl_student.py [--table pa/phase_table_r1.json]
         [--extra request_size bytes_per_rank total_bytes] [--margin 0.1] [--tau 0.1]
"""

import argparse
import json
from itertools import product

import numpy as np
from common import as_features
from ssl_eval import evaluate, load_runs
from ssl_teacher import TEACHER, diff_matrix, pair_loss, teacher_pairs

from ftio.modeling.assignment_matcher import AssignmentMatcher

BASE = list(TEACHER)  # read_fraction, relative_volume, period
LEVELS = (0.0, 0.25, 0.5, 1.0, 2.0)


def features_of(names: list[str], w) -> dict:
    """as_features without zero weights (a zero weight is no descriptor)."""
    keep = [(n, x) for n, x in zip(names, w, strict=True) if x > 0]
    return as_features([n for n, _ in keep], np.array([x for _, x in keep]))


def fmt(s, ari) -> str:
    return f"held {s[0]:2}/{s[1]:<2} train {s[2]:3}/{s[3]:<3} R@1 {s[4]:3}/{s[5]:<3} ARI {ari:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default="pa/phase_table_r1.json")
    parser.add_argument(
        "--extra", nargs="+", default=["request_size", "bytes_per_rank", "total_bytes"]
    )
    parser.add_argument("--levels", nargs="+", type=float, default=list(LEVELS))
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--labels", choices=["vote", "index"], default="vote")
    parser.add_argument("--out", default="pa/ssl_student.json")
    a = parser.parse_args()

    names = BASE + a.extra
    W = np.array(
        [[1.0] * len(BASE) + list(c) for c in product(a.levels, repeat=len(a.extra))]
    )
    threshold = AssignmentMatcher().threshold
    runs_of = load_runs(a.table, a.labels)

    loss_of, n_pairs = {}, {}
    print(
        f"teacher pairs (margin >= {a.margin}), precision vs truth for information only"
    )
    for ds, runs in runs_of.items():
        pairs = [p for p in teacher_pairs(runs, a.extra) if p["margin"] >= a.margin]
        n_pairs[ds] = len(pairs)
        prec = np.mean([p["correct"] for p in pairs]) if pairs else np.nan
        print(f"  {ds:28} {len(pairs):3} pairs  precision {prec:.3f}")
        losses = [
            pair_loss(
                diff_matrix(p["phase"], p["refs"], names), p["pos"], W, a.tau, threshold
            )
            for p in pairs
        ]
        loss_of[ds] = np.sum(losses, axis=0) if losses else np.zeros(len(W))

    hand = [1.0] * len(BASE) + [0.0] * len(a.extra)
    clean = [1.0, 1.0, 0.0] + [1.0 if n == "request_size" else 0.0 for n in a.extra]

    def choose(datasets: list[str]) -> tuple[np.ndarray, int]:
        """Lowest mean loss over the datasets' pairs; ties -> smaller extra weight."""
        n = sum(n_pairs[d] for d in datasets)
        loss = sum(loss_of[d] for d in datasets) / max(n, 1)
        tie = np.flatnonzero(loss <= loss.min() + 1e-9)
        return W[min(tie, key=lambda i: W[i, len(BASE) :].sum())], len(tie)

    result, totals = {}, {}
    print(f"\nleave one dataset out, labels={a.labels}; weights {' '.join(names)}")
    for ds, runs in runs_of.items():
        best, n_tie = choose([d for d in runs_of if d != ds])
        result[ds] = {"weights": dict(zip(names, best.tolist(), strict=True))}
        print(f"{ds}: student {' '.join(f'{x:g}' for x in best)}  ({n_tie} tied)")
        for label, w in (("teacher", hand), ("rf+rv+rs", clean), ("student", best)):
            s, ari = evaluate(runs, features_of(names, w))
            result[ds][label] = {"score": s.tolist(), "ari": float(ari)}
            app = ds.split("_")[0]
            totals[(app, label)] = totals.get((app, label), 0) + s
            print(f"  {label:9} {fmt(s, ari)}")

    print("\ntotals")
    for (app, label), s in sorted(totals.items()):
        print(
            f"  {app:5} {label:9} held {s[0]}/{s[1]}  train {s[2]}/{s[3]}  R@1 {s[4]}/{s[5]}"
        )
    final, n_tie = choose(list(runs_of))  # all datasets: the frozen student
    final_w = dict(zip(names, final.tolist(), strict=True))
    print(
        f"\nfinal student (all datasets): {' '.join(f'{x:g}' for x in final)}  ({n_tie} tied)"
    )
    with open(a.out, "w") as fh:
        json.dump(
            {"args": vars(a), "per_dataset": result, "final": final_w}, fh, indent=1
        )
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
