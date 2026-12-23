"""Learn matcher weights from the decisions of the hand-weight matcher (teacher).

The teacher (rf+rv+period at 1, 1, 1, recurrences on) matches each dataset's
runs in rank order. For every phase it assigns to an existing family:
  positive   the reference of the chosen family
  negatives  the other families' references and the new-family threshold
             (without the threshold, read_fraction gets weight 0)
Only confident pairs are used (margin to the second-best family >= --margin).
Student weights are chosen by InfoNCE on a grid. Leave one dataset out.

Usage: python pa/ssl_teacher.py [--features read_fraction relative_volume period]
                                [--margin 0.1] [--tau 0.1] [--step 0.05]
"""

import argparse
import json

import numpy as np
from common import as_features, homes, quiet, simplex
from ssl_eval import evaluate, load_runs

from ftio.modeling.assignment_matcher import AssignmentMatcher
from ftio.modeling.phase_matcher import DESCRIPTOR_KINDS, NEW_FAMILY, parse_features

TEACHER = parse_features(["read_fraction", "relative_volume", "period"])


class Recorder(AssignmentMatcher):
    """Teacher that keeps the references and costs of the last matched run.

    extra: descriptors stored in the references but not used in the costs.
    """

    def __init__(self, features, extra=None):
        super().__init__(features=features, recurrences=True)
        self.extra = extra or {}

    def _reference(self, fam, ranks):
        used = self.features
        self.features = {**used, **self.extra}
        ref = super()._reference(fam, ranks)  # trend for rank-dependent ones
        self.features = used
        self._refs[(fam.family_id, ranks)] = ref  # built before this run is added
        return ref

    def cost_matrix(self, run, fids):
        cost = super().cost_matrix(run, fids)
        self._last = (run, fids, cost)
        return cost

    def match_run(self, run):
        self._refs, self._last = {}, None
        return super().match_run(run)


def teacher_pairs(runs, extra=()) -> list[dict]:
    """The teacher's comparisons in one dataset, one per assigned phase.
    `extra`: descriptors added to the stored references (not to the costs)."""
    teacher = Recorder(TEACHER, parse_features(list(extra)))
    pairs, members = [], {}
    for phases, labels in runs:
        with quiet():
            matches = teacher.match_run(phases)
        lab = {p.phase_id: x for p, x in zip(phases, labels, strict=True)}
        for m in matches:
            if lab[m.phase.phase_id] is not None:
                members.setdefault(m.family_id, []).append(lab[m.phase.phase_id])
        if teacher._last is None:
            continue
        run, fids, cost = teacher._last
        by_phase = {m.phase.phase_id: m for m in matches}
        for i, v in enumerate(run):
            m = by_phase[v.phase_id]
            if m.case == NEW_FAMILY or len(fids) < 2:
                continue  # no reference, or no negative
            row = cost[i, : len(fids)]
            j = fids.index(m.family_id)
            margin = float(np.min(np.delete(row, j)) - row[j])
            pairs.append(
                {
                    "phase": v.as_dict(),
                    "refs": [teacher._refs[(f, v.ranks)] for f in fids],
                    "pos": j,
                    "margin": margin,
                    "label": lab[v.phase_id],
                    "family": m.family_id,
                }
            )
    h = homes(members)  # label -> family, for the precision of the pairs only
    for p in pairs:
        p["correct"] = p["label"] is not None and h.get(p["label"]) == p["family"]
    return pairs


def diff_matrix(phase: dict, refs: list[dict], feats: list[str]) -> np.ndarray:
    """len(refs) x K per-feature distances as phase_distance; NaN where missing."""
    out = np.full((len(refs), len(feats)), np.nan)
    for c, ref in enumerate(refs):
        for k, f in enumerate(feats):
            x, y = phase.get(f, np.nan), ref.get(f, np.nan)
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            if DESCRIPTOR_KINDS[f] == "log":
                if x > 0 and y > 0:
                    out[c, k] = abs(np.log(x / y))
            else:
                out[c, k] = abs(x - y)
    return out


def pair_loss(
    D: np.ndarray, pos: int, W: np.ndarray, tau: float, threshold: float
) -> np.ndarray:
    """InfoNCE of one pair for all grid points: masked weighted mean as
    phase_distance, plus the new-family candidate at `threshold`."""
    have = np.isfinite(D)
    Dz = np.where(have, D, 0.0)
    norm = have.astype(float) @ W.T
    d = np.where(norm > 0, (Dz @ W.T) / np.maximum(norm, 1e-12), np.inf)  # C x G
    d = np.vstack([d, np.full(len(W), threshold)])  # + "new family" slot
    lg = -d / tau
    m = lg.max(axis=0)
    return m + np.log(np.exp(lg - m).sum(axis=0)) - lg[pos]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default="pa/phase_table.json")
    parser.add_argument(
        "--features", nargs="+", default=["read_fraction", "relative_volume", "period"]
    )
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--step", type=float, default=0.05, help="grid step in shares")
    parser.add_argument("--out", default="pa/ssl_teacher.json")
    a = parser.parse_args()
    feats = a.features
    unknown = [f for f in feats if f not in DESCRIPTOR_KINDS]
    if unknown:
        parser.error(f"unknown features {unknown}")

    runs_of = load_runs(a.table, "vote")
    threshold = AssignmentMatcher().threshold  # cost of opening a new family
    W = simplex(len(feats), a.step)
    hand = np.ones(len(feats))
    # grid point closest to 1, 1, 1 (not on the grid for every step)
    hand_i = int(np.argmin(np.abs(W - hand).sum(axis=1)))

    pairs_of = {ds: teacher_pairs(runs) for ds, runs in runs_of.items()}
    allp = [p for ps in pairs_of.values() for p in ps]
    print(f"teacher pairs: {len(allp)}; precision vs labels by margin (evaluation only)")
    for m in (0.0, 0.05, 0.1, 0.2, 0.3):
        sel = [p for p in allp if p["margin"] >= m]
        prec = np.mean([p["correct"] for p in sel]) if sel else np.nan
        print(f"  margin >= {m:4.2f}: {len(sel):4} pairs, precision {prec:.3f}")

    loss_of = {}  # dataset -> (summed loss per grid point, pairs used)
    for ds, ps in pairs_of.items():
        total, n = np.zeros(len(W)), 0
        for p in ps:
            if p["margin"] < a.margin:
                continue
            D = diff_matrix(p["phase"], p["refs"], feats)
            total += pair_loss(D, p["pos"], W, a.tau, threshold)
            n += 1
        loss_of[ds] = (total, n)

    print(
        f"\nstudent features {' '.join(feats)}; margin {a.margin}, tau {a.tau}, "
        f"new-family threshold {threshold}, {len(W)} grid points"
    )
    print(
        f"  {'held-out dataset':30} {'pairs':>5} {'weights':>{6 * len(feats)}}   "
        f"learned: held train  ARI  R@1     hand: held train  ARI  R@1"
    )
    tot = {"learned": np.zeros(6, int), "hand": np.zeros(6, int)}
    aris = {"learned": [], "hand": []}
    result = {"args": vars(a), "loo": {}}
    for ds in sorted(runs_of):
        others = [loss_of[o] for o in loss_of if o != ds]
        n = sum(c for _, c in others)
        loss = sum(t for t, _ in others) / max(n, 1)
        w = W[int(np.argmin(loss))]
        line = (
            f"  {ds.replace('synthetic_', ''):30} {n:>5} "
            f"{' '.join(f'{x:5.2f}' for x in w)}"
        )
        result["loo"][ds] = {"weights": w.tolist(), "pairs": n}
        for key, ww in (("learned", w), ("hand", hand)):
            s, ari = evaluate(runs_of[ds], as_features(feats, ww))
            tot[key] += s
            aris[key].append(ari)
            result["loo"][ds][key] = {"scores": s.tolist(), "ari": ari}
            line += f"   {s[0]:>2}/{s[1]:<2} {s[2]:>3}/{s[3]:<3} {ari:4.2f} {s[4]:>3}/{s[5]:<3}"
        print(line)
    for key in ("learned", "hand"):
        h, nh, t, nt, hits, n = tot[key]
        print(
            f"  total {key:8} {h}/{nh}  {t}/{nt}  ARI {np.mean(aris[key]):.2f}  "
            f"R@1 {hits}/{n}"
        )

    n = sum(c for _, c in loss_of.values())
    loss = sum(t for t, _ in loss_of.values()) / max(n, 1)
    best = int(np.argmin(loss))
    near = W[loss <= loss[best] * 1.01]
    print(
        f"\nall datasets ({n} pairs): weights {' '.join(f'{x:.2f}' for x in W[best])}, "
        f"loss {loss[best]:.4f} (hand {loss[hand_i]:.4f}); {len(near)} grid points within "
        "1% of the best, ranges: "
        + ", ".join(
            f"{f} {lo:.2f}-{hi:.2f}"
            for f, lo, hi in zip(feats, near.min(axis=0), near.max(axis=0), strict=True)
        )
    )
    result["all"] = {
        "weights": W[best].tolist(),
        "loss": float(loss[best]),
        "hand_loss": float(loss[hand_i]),
        "near_best": len(near),
        "pairs": n,
    }
    with open(a.out, "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
