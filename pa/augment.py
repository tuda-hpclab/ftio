"""Augmented views of phases for contrastive training.

jitter      Gaussian noise per feature (JITTER_SD); shares stay in [0, 1].
scale_view  the same run at another rank count: every log_period moves by
            -(alpha + eps_i) * log k, then jitter.

Noise sizes and scaling ranges come from synthetic data only (pa/README.md).

Usage: python pa/augment.py   (prints two views of a few phases)
"""

import json

import numpy as np

FEATURES = ("read_fraction", "relative_volume", "log_period")
JITTER_SD = {"read_fraction": 0.01, "relative_volume": 0.14, "log_period": 0.10}
BOUNDED = ("read_fraction", "relative_volume")  # stay in [0, 1]


def feature_matrix(rows: list[dict]) -> np.ndarray:
    """rows of pa/phase_table.json -> n x len(FEATURES) array."""
    return np.array([[r[f] for f in FEATURES] for r in rows], dtype=float)


def jitter(
    x: np.ndarray,
    rng: np.random.Generator,
    sd_of: dict = JITTER_SD,
    period_sd: np.ndarray | None = None,
) -> np.ndarray:
    """One view: Gaussian noise per feature, bounded features clipped to [0, 1].

    period_sd: optional log_period sd per row (e.g. period_step_sd); NaN rows
    fall back to sd_of["log_period"].
    """
    sd = np.tile([sd_of[f] for f in FEATURES], (len(x), 1)).astype(float)
    if period_sd is not None:
        i = FEATURES.index("log_period")
        sd[:, i] = np.where(np.isfinite(period_sd), period_sd, sd[:, i])
    out = x + rng.normal(0.0, 1.0, size=x.shape) * sd
    for f in BOUNDED:
        i = FEATURES.index(f)
        out[:, i] = np.clip(out[:, i], 0.0, 1.0)
    return out


def views(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two independent views of every phase (row) of x."""
    return jitter(x, rng), jitter(x, rng)


# simulated scaling: rank factor k = 2^u in either direction, run exponent
# alpha, per-phase deviation eps ~ N(0, EPS_SD)
LOG2_K = (1.0, 5.0)  # k = 2 ... 32, as between the runs of one dataset
ALPHA = (-0.3, 1.0)  # weak ~ -0.1, strong ~ 0.8; 1 = period ~ 1/p
EPS_SD = 0.01
SCALE_JITTER_SD = dict(JITTER_SD, log_period=0.026)  # fallback without period_step_sd


def scale_view(
    x: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    period_sd: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """The run x (one row per phase) simulated at another rank count, jittered.

    Args:
        x: n x len(FEATURES) features of ONE run.
        groups: n group ids; phases of one group (a phase and its recurrences,
            same_as) get the same eps.
        rng: random generator.
        period_sd: optional log_period jitter per phase (period_sd_of(rows)).

    Returns:
        (view, info): info holds log_k (natural log, signed), alpha, the common
        shift alpha * log_k and the eps per phase. For checks only, not used in
        training.
    """
    log_k = np.log(2.0) * rng.uniform(*LOG2_K) * rng.choice((-1.0, 1.0))
    alpha = rng.uniform(*ALPHA)
    ids, inverse = np.unique(groups, return_inverse=True)
    eps = rng.normal(0.0, EPS_SD, size=len(ids))[inverse]
    out = x.copy()
    out[:, FEATURES.index("log_period")] -= (alpha + eps) * log_k
    info = {"log_k": log_k, "alpha": alpha, "shift": alpha * log_k, "eps": eps}
    return jitter(out, rng, SCALE_JITTER_SD, period_sd), info


def period_sd_of(rows: list[dict]) -> np.ndarray:
    """period_step_sd per row (NaN if the table has no such column)."""
    return np.array([r.get("period_step_sd", np.nan) for r in rows], dtype=float)


def groups_of(rows: list[dict]) -> np.ndarray:
    """Group id per phase of one run: its own phase_id, or the one it repeats."""
    return np.array(
        [r["same_as"] if r["same_as"] is not None else r["phase_id"] for r in rows]
    )


def main() -> None:
    with open("pa/phase_table.json") as fh:
        rows = [r for r in json.load(fh)["rows"] if r["usable"]]
    x = feature_matrix(rows)
    v1, v2 = views(x, np.random.default_rng(0))
    print(f"{len(rows)} usable phases; features {FEATURES}")
    for i in range(5):
        print(f"  {rows[i]['run']} id{rows[i]['phase_id']}")
        for name, v in (("phase ", x), ("view 1", v1), ("view 2", v2)):
            print(
                f"    {name}  "
                + "  ".join(
                    f"{f} {val:7.3f}" for f, val in zip(FEATURES, v[i], strict=True)
                )
            )


if __name__ == "__main__":
    main()
