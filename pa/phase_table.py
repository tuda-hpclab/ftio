"""Build pa/phase_table.json: one row per FTIO phase of the synthetic datasets.

Each row is PhaseVector.as_dict() plus:
  source, dataset, run      where the phase comes from
  same_as                   phase_id this phase repeats in its run, or None
  n_truth_phases            number of true phases of the run
  log_period                log of the period
  period_step_sd            noise of log_period from FTIO's frequency resolution
  usable                    label-free training filter: finite features, >= 1 period long
  label_index, label_vote, vote_purity    truth labels, for evaluation only

FTIO options per dataset come from holdout_eval.ftio_options.
Runs where FTIO finds no phase are listed under "failed". If a dataset has no
traces, the script stops and does not write a table.

Usage: python pa/phase_table.py [--out pa/phase_table.json]
"""

import argparse
import glob
import json
import os
from datetime import datetime

import numpy as np
from common import ROOT, find_trace, quiet  # pa/ is on sys.path when run as a script
from holdout_eval import ftio_options, truth_label
from truth_labels import label_run

from ftio.modeling.phase_vector import FTIO_ARGS, phase_vectors

EXPORT = f"{ROOT}/campaign/export"  # HACC-IO and IOR, not used yet
# added after FTIO_ARGS for HACC-IO and IOR, as in their campaign
EXTRA_ARGS = ["--pa-method", "none"]
FEATURES = ("read_fraction", "relative_volume", "period")
MIN_PERIODS = 1.0  # usable: duration >= MIN_PERIODS x period


# training datasets: the 11 the first baseline (feature_sweep, ssl_eval) was
# scored on, plus the two 3-state strong-scaling datasets, so strong scaling is
# not a single dataset. The *_ts folders are left out until their FTIO options
# are known.
DATASETS = (
    "synthetic_2states_strong",
    "synthetic_2states_weak",
    "synthetic_2states_weak_malleable",
    "synthetic_3states_reordered_diff",
    "synthetic_3states_reordered_diff_iter",
    "synthetic_3states_reordered_same",
    "synthetic_3states_reordered_same_iter",
    "synthetic_3states_repeated",
    "synthetic_3states_weak_malleable",
    "synthetic_3states_weak_mixrw_iter",
    "synthetic_3states_weak_mixrw_v2",
    "synthetic_3states_strong_mixrw",
    "synthetic_3states_strong_mixrw_comm",
)


def sources() -> list[tuple[str, str]]:
    """(source, dataset folder) for every training dataset (DATASETS).

    Synthetic only; HACC-IO and IOR are test data (pa/test_data_log.md).
    """
    return [("synthetic", f"{ROOT}/{ds}") for ds in DATASETS]


def dataset_args(source: str, dataset: str) -> list[str]:
    """FTIO options added after FTIO_ARGS."""
    if source == "synthetic":
        args, _ = ftio_options(dataset)
        return args
    return EXTRA_ARGS


def period_step_sd(v) -> float:
    """sd of log_period from the DFT bin width: median(period / T) / sqrt(12)."""
    windows = [
        w for w in (v.state.predictions if v.state else []) if w.dominant_freq[0] > 0
    ]
    steps = [
        1.0 / (w.dominant_freq[0] * (w.t_end - w.t_start))
        for w in windows
        if w.t_end > w.t_start
    ]
    return float(np.median(steps) / np.sqrt(12)) if steps else np.nan


def usable(row: dict) -> bool:
    """Label-free training filter."""
    finite = all(np.isfinite(row.get(k, np.nan)) for k in FEATURES)
    return finite and row["duration"] >= MIN_PERIODS * row["period"]


def rows_of_dataset(source: str, ds: str, args: list[str], failed: list) -> list[dict]:
    """One row per detected phase of every run of a dataset, FTIO run with `args`."""
    rows = []
    dataset = os.path.basename(ds)
    truth_files = sorted(
        glob.glob(f"{ds}_truth/*.json"), key=lambda p: int(os.path.basename(p)[:-5])
    )
    if not any(find_trace(ds, os.path.basename(tf)[:-5]) for tf in truth_files):
        raise SystemExit(
            f"no runs found in {ds}: expected <ranks>.json[l] there and in {ds}_truth. "
            "Set FTIO_SYNTHETIC to the folder with the traces. No table was written."
        )
    for tf in truth_files:
        p = os.path.basename(tf)[:-5]
        trace = find_trace(ds, p)
        if trace is None:
            failed.append({"run": f"{dataset}/{p}", "reason": "no trace file"})
            continue
        with open(tf) as fh:
            truth = json.load(fh)["phases"]
        try:
            with quiet():
                vectors = phase_vectors(trace, args)
        except ValueError as e:
            failed.append({"run": f"{dataset}/{p}", "reason": str(e)})
            continue
        for v, idx in zip(vectors, label_run(vectors, truth), strict=True):
            vote, purity = truth_label(v, truth)
            row = v.as_dict()
            row.update(
                source=source,
                dataset=dataset,
                run=f"{dataset}/{p}",
                same_as=v.same_as,  # earlier phase of the run this one repeats, or None
                n_truth_phases=len(truth),
                log_period=float(np.log(v.period)) if v.period > 0 else np.nan,
                period_step_sd=period_step_sd(v),
                label_index=idx,
                label_vote=vote,
                vote_purity=purity,
            )
            row["usable"] = bool(usable(row))  # np.bool_ would be saved as 1.0
            rows.append(row)
    return rows


def summary(rows: list[dict], failed: list) -> None:
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src]
        runs = {r["run"] for r in rs}
        labelled = {r["run"] for r in rs if r["label_index"] is not None}
        print(
            f"{src:9}: {len(runs):3} runs ({len(labelled)} index-labelled), "
            f"{len(rs):3} phases, {sum(r['usable'] for r in rs):3} usable"
        )
    for f in failed:
        print(f"  failed {f['run']}: {f['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="pa/phase_table.json")
    a = parser.parse_args()

    rows, failed, used_args = [], [], {}
    for source, ds in sources():
        dataset = os.path.basename(ds)
        used_args[dataset] = dataset_args(source, dataset)
        print(f"{source}: {dataset}  {' '.join(used_args[dataset])}")
        rows += rows_of_dataset(source, ds, used_args[dataset], failed)

    out = {
        "created": datetime.now().isoformat(timespec="seconds"),
        # FTIO runs with FTIO_ARGS followed by the dataset's options (later wins)
        "ftio_args": {"base": FTIO_ARGS, "per_dataset": used_args},
        "min_periods": MIN_PERIODS,
        "failed": failed,
        "rows": rows,
    }
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print()
    summary(rows, failed)
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
