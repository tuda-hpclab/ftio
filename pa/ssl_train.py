"""Learn matcher weights with InfoNCE on simulated scaling (augment.scale_view).

Positive: the same phase in a scaled view of its run. Negatives: the other
phases of that view, except recurrences of the same phase. The common period
shift between the two views is removed first; the matcher used for scoring does
not do this (run_shift is off). Weights (read_fraction, relative_volume, period)
sum to 3 and are found by grid search. Leave one dataset out; the held-out
dataset is scored with ssl_eval.

Usage: python pa/ssl_train.py [--tau 0.1] [--draws 50] [--step 0.05] [--seed 0]
"""

import argparse
import json
from collections import defaultdict
from itertools import permutations

import numpy as np
from augment import (
    SCALE_JITTER_SD,
    feature_matrix,
    groups_of,
    jitter,
    period_sd_of,
    scale_view,
)
from common import as_features, simplex
from ssl_eval import evaluate, load_runs

FEATS = ["read_fraction", "relative_volume", "period"]
HAND = np.ones(3)


def pair_losses(a, v, groups, W, tau) -> tuple[np.ndarray, int]:
    """Summed symmetric InfoNCE over the anchors of one pair of views, per grid point.

    a, v: n x 3 (read_fraction, relative_volume, log_period) anchor and scaled view.
    Returns (loss per grid point, number of anchors).
    """
    n = len(a)
    lin = np.abs(a[:, None, :2] - v[None, :, :2])  # n x n x 2
    dl = v[None, :, 2] - a[:, None, 2]  # n x n, log p'_j - log p_i
    shifts = dl.ravel()  # one candidate shift per pair of phases
    A = np.concatenate(  # S x n x n x 3
        [
            np.broadcast_to(lin, (len(shifts), n, n, 2)),
            np.abs(dl[None] - shifts[:, None, None])[..., None],
        ],
        axis=-1,
    )
    perms = np.array(list(permutations(range(n))))  # P x n
    C = A[:, np.arange(n), perms, :].sum(axis=2)  # S x P x 3: per shift, assignment
    best = (C @ W.T).min(axis=1).argmin(axis=0)  # grid point -> shift index
    d = np.einsum("gijk,gk->gij", A[best], W) / 3.0  # weighted mean, as phase_distance
    mask = (groups[:, None] != groups[None, :]) | np.eye(n, dtype=bool)
    logits = np.where(mask, -d / tau, -np.inf)
    idx = np.arange(n)
    loss = np.zeros(len(W))
    for lg in (logits, logits.transpose(0, 2, 1)):  # anchor -> view and back
        m = lg.max(axis=2, keepdims=True)
        lse = (m + np.log(np.exp(lg - m).sum(axis=2, keepdims=True)))[..., 0]
        loss += (lse - lg[:, idx, idx]).sum(axis=1)
    return loss, 2 * n


def dataset_losses(rows, W, tau, draws, seed) -> dict[str, tuple[np.ndarray, int]]:
    """dataset -> (summed loss per grid point, anchors)."""
    rng = np.random.default_rng(seed)
    by_run = defaultdict(list)
    for r in rows:
        if r["usable"]:
            by_run[(r["dataset"], r["run"])].append(r)
    out = {}
    for (ds, _), rs in sorted(by_run.items()):
        x, g, psd = feature_matrix(rs), groups_of(rs), period_sd_of(rs)
        if len(np.unique(g)) < 2:
            continue  # no negative
        total, count = out.get(ds, (np.zeros(len(W)), 0))
        for _ in range(draws):
            a = jitter(x, rng, SCALE_JITTER_SD, psd)
            v, _ = scale_view(x, g, rng, psd)
            loss, k = pair_losses(a, v, g, W, tau)
            total, count = total + loss, count + k
        out[ds] = (total, count)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default="pa/phase_table.json")
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--draws", type=int, default=50, help="view pairs per run")
    parser.add_argument("--step", type=float, default=0.05, help="grid step in shares")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="pa/ssl_train.json")
    a = parser.parse_args()

    with open(a.table) as fh:
        rows = json.load(fh)["rows"]
    W = simplex(3, a.step)
    per_ds = dataset_losses(rows, W, a.tau, a.draws, a.seed)
    runs_of = load_runs(a.table, "vote")
    # grid point closest to 1, 1, 1 (not on the grid for every step)
    hand_i = int(np.argmin(np.abs(W - HAND).sum(axis=1)))

    print(f"tau {a.tau}, {a.draws} draws/run, {len(W)} grid points; weights rf/rv/period")
    print(
        f"  {'held-out dataset':30} {'weights':>17}   learned: held train  ARI  R@1"
        f"     hand: held train  ARI  R@1"
    )
    tot = {"learned": np.zeros(6, int), "hand": np.zeros(6, int)}
    aris = {"learned": [], "hand": []}
    result = {"args": vars(a), "loo": {}}
    for ds in sorted(runs_of):
        others = [per_ds[o] for o in per_ds if o != ds]
        loss = sum(t for t, _ in others) / sum(c for _, c in others)
        w = W[int(np.argmin(loss))]
        line = f"  {ds.replace('synthetic_', ''):30} {' '.join(f'{x:5.2f}' for x in w)}"
        result["loo"][ds] = {"weights": w.tolist()}
        for key, ww in (("learned", w), ("hand", HAND)):
            s, ari = evaluate(runs_of[ds], as_features(FEATS, ww))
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

    loss = sum(t for t, _ in per_ds.values()) / sum(c for _, c in per_ds.values())
    best = int(np.argmin(loss))
    near = W[loss <= loss[best] * 1.01]
    print(
        f"\nall datasets: weights {' '.join(f'{x:.2f}' for x in W[best])}, "
        f"loss {loss[best]:.4f} (hand {loss[hand_i]:.4f}); {len(near)} grid points "
        f"within 1% of the best, weight ranges there: "
        + ", ".join(
            f"{n} {lo:.2f}-{hi:.2f}"
            for n, lo, hi in zip(FEATS, near.min(axis=0), near.max(axis=0), strict=True)
        )
    )
    print(
        "  --features "
        + " ".join(f"{n}:{x:.2f}" for n, x in zip(FEATS, W[best], strict=True))
    )
    result["all"] = {
        "weights": W[best].tolist(),
        "loss": float(loss[best]),
        "hand_loss": float(loss[hand_i]),
        "near_best": len(near),
    }
    with open(a.out, "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
