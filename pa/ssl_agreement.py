"""Choose weights by how well their matching agrees with the teacher's.

For every grid point the matcher runs on each dataset, and its families are
compared with the teacher's on the teacher's confident phases (ARI). Many
points tie; two are reported: lowest InfoNCE loss ("loss") and farthest from
the edge of the tie region ("centre"). Leave one dataset out.

Usage: python pa/ssl_agreement.py [--tau 0.1] [--margin 0.1] [--step 0.05]
"""

import argparse
import json

import numpy as np
from common import as_features, quiet, simplex
from sklearn.metrics import adjusted_rand_score
from ssl_eval import evaluate, load_runs
from ssl_teacher import TEACHER, Recorder, diff_matrix, pair_loss, teacher_pairs

from ftio.modeling.assignment_matcher import AssignmentMatcher
from ftio.modeling.phase_matcher import NEW_FAMILY

FEATS = ["read_fraction", "relative_volume", "period"]


def families(runs, features, recorder=False):
    """(run index, phase_id) -> family, and the teacher's margin per phase.

    The margin (second-best family cost - chosen) is inf where there was no
    competing family: founders of a family, the first run, repeats.
    """
    if recorder:
        m = Recorder(features)
    else:
        m = AssignmentMatcher(features=features, recurrences=True)
    fam, margin = {}, {}
    for k, (phases, _) in enumerate(runs):
        with quiet():
            matches = m.match_run(phases)
        for x in matches:
            fam[(k, x.phase.phase_id)] = x.family_id
        if recorder and m._last is not None:
            run, fids, cost = m._last
            by_phase = {x.phase.phase_id: x for x in matches}
            for i, v in enumerate(run):
                x = by_phase[v.phase_id]
                if x.case != NEW_FAMILY and len(fids) >= 2:
                    row = cost[i, : len(fids)]
                    j = fids.index(x.family_id)
                    margin[(k, v.phase_id)] = float(np.min(np.delete(row, j)) - row[j])
    for key in fam:
        margin.setdefault(key, np.inf)
    return fam, margin


def centre(W: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """The grid point of the tie region farthest (L1) from any point outside it."""
    inside, outside = W[tie], W[~tie]
    if not len(outside):
        return inside.mean(axis=0)
    dist = np.abs(inside[:, None, :] - outside[None, :, :]).sum(axis=2).min(axis=1)
    return inside[int(np.argmax(dist))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default="pa/phase_table.json")
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--step", type=float, default=0.05, help="grid step in shares")
    parser.add_argument("--out", default="pa/ssl_agreement.json")
    a = parser.parse_args()

    runs_of = load_runs(a.table, "vote")
    W = simplex(len(FEATS), a.step)
    threshold = AssignmentMatcher().threshold

    agree, loss_of = {}, {}
    for ds, runs in runs_of.items():
        tfam, tmargin = families(runs, TEACHER, recorder=True)
        keys = [k for k in tfam if tmargin[k] >= a.margin]
        teacher = [tfam[k] for k in keys]
        ari = np.zeros(len(W))
        for g, w in enumerate(W):
            sfam, _ = families(runs, as_features(FEATS, w))
            ari[g] = adjusted_rand_score(teacher, [sfam[k] for k in keys])
        agree[ds] = ari
        total, n = np.zeros(len(W)), 0
        for p in teacher_pairs(runs):
            if p["margin"] >= a.margin:
                D = diff_matrix(p["phase"], p["refs"], FEATS)
                total += pair_loss(D, p["pos"], W, a.tau, threshold)
                n += 1
        loss_of[ds] = (total, n)

    print(
        f"agreement with the teacher, then loss (tau {a.tau}) or centre; "
        f"{len(W)} grid points"
    )
    print(
        f"  {'held-out dataset':30} {'tie':>4}   {'loss: weights':>17} held train  ARI"
        f"   {'centre: weights':>17} held train  ARI   hand: held train  ARI"
    )
    tot = {k: np.zeros(6, int) for k in ("loss", "centre", "hand")}
    aris = {k: [] for k in tot}
    result = {"args": vars(a), "loo": {}}
    for ds in sorted(runs_of):
        others = [o for o in runs_of if o != ds]
        agreement = np.mean([agree[o] for o in others], axis=0)
        tie = agreement >= agreement.max() - 1e-9
        L = sum(loss_of[o][0] for o in others) / max(
            sum(loss_of[o][1] for o in others), 1
        )
        idx = np.flatnonzero(tie)
        chosen = {
            "loss": W[idx[np.argmin(L[idx])]],
            "centre": centre(W, tie),
            "hand": np.ones(len(FEATS)),
        }
        line = f"  {ds.replace('synthetic_', ''):30} {int(tie.sum()):>4}"
        result["loo"][ds] = {"tie": int(tie.sum())}
        for key, w in chosen.items():
            s, ari = evaluate(runs_of[ds], as_features(FEATS, w))
            tot[key] += s
            aris[key].append(ari)
            result["loo"][ds][key] = {
                "weights": w.tolist(),
                "scores": s.tolist(),
                "ari": ari,
            }
            ws = "" if key == "hand" else " ".join(f"{x:5.2f}" for x in w)
            line += f"   {ws:>17} {s[0]:>2}/{s[1]:<2} {s[2]:>3}/{s[3]:<3} {ari:4.2f}"
        print(line)
    for key in tot:
        h, nh, t, nt, hits, n = tot[key]
        print(
            f"  total {key:7} {h}/{nh}  {t}/{nt}  ARI {np.mean(aris[key]):.2f}  "
            f"R@1 {hits}/{n}"
        )

    agreement = np.mean(list(agree.values()), axis=0)
    tie = agreement >= agreement.max() - 1e-9
    region = W[tie]
    print(
        f"\nall datasets: {int(tie.sum())} grid points agree best with the teacher "
        f"(agreement {agreement.max():.3f}); ranges "
        + ", ".join(
            f"{f} {lo:.2f}-{hi:.2f}"
            for f, lo, hi in zip(FEATS, region.min(0), region.max(0), strict=True)
        )
        + f"; centre {' '.join(f'{x:.2f}' for x in centre(W, tie))}"
    )
    result["all"] = {
        "tie": int(tie.sum()),
        "agreement": float(agreement.max()),
        "centre": centre(W, tie).tolist(),
        "region_min": region.min(0).tolist(),
        "region_max": region.max(0).tolist(),
    }
    with open(a.out, "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
