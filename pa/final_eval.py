"""Final evaluation on the test set r2, with the setup frozen in test_data_log.md.

Builds the r2 phase table (same row format and FTIO options as build_r1:
FTIO_ARGS + --pa-method none) and scores the five frozen configurations with
ssl_eval's protocol (last run held out). Run once; nothing may be changed
afterwards. Datasets of the frozen list that are not exported yet are listed
as missing, not replaced.

Usage: python pa/final_eval.py [--table pa/phase_table_r2.json] [--out pa/final_r2.json]
"""

import argparse
import json
import os
from datetime import datetime

import phase_table as pt  # pa/ is on sys.path when run as a script
from common import as_features
from ssl_eval import evaluate, load_runs

R2 = (
    "hacc_2states_weak_r2",
    "hacc_2states_strong_r2",
    "hacc_3states_weak_mixrw_r2",
    "ior_2states_weak_r2",
)
NAMES = ["read_fraction", "relative_volume", "period", "request_size"]
CONFIGS = {  # frozen 2026-12-09 (test_data_log.md)
    "teacher": (1, 1, 1, 0),
    "student": (1, 1, 1, 0.5),
    "syn_centre": (2.10, 0, 0.90, 0),
    "syn_infonce": (1.2, 0.15, 1.65, 0),
    "rf+rv+rs": (1, 1, 0, 1),
}


def build(path: str) -> list[str]:
    rows, failed, present = [], [], []
    for ds in R2:
        assert ds.endswith("_r2")
        if not os.path.isdir(f"{pt.EXPORT}/{ds}"):
            continue
        present.append(ds)
        print(f"{ds}  {' '.join(pt.EXTRA_ARGS)}", flush=True)
        rows += pt.rows_of_dataset(
            ds.split("_")[0], f"{pt.EXPORT}/{ds}", pt.EXTRA_ARGS, failed
        )
    out = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "ftio_args": {
            "base": pt.FTIO_ARGS,
            "per_dataset": dict.fromkeys(present, pt.EXTRA_ARGS),
        },
        "min_periods": pt.MIN_PERIODS,
        "failed": failed,
        "rows": rows,
    }
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    pt.summary(rows, failed)
    return present


def features_of(w) -> dict:
    keep = [(n, x) for n, x in zip(NAMES, w, strict=True) if x > 0]
    return as_features([n for n, _ in keep], [x for _, x in keep])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default="pa/phase_table_r2.json")
    parser.add_argument("--out", default="pa/final_r2.json")
    a = parser.parse_args()
    for path in (a.table, a.out):  # the final result of 2026-12-09 must not be replaced
        if os.path.exists(path):
            parser.error(f"{path} exists, choose another --table and --out")

    present = build(a.table)
    missing = [d for d in R2 if d not in present]
    print(f"missing (not exported): {', '.join(missing) or 'none'}")

    result = {"missing": missing, "labels": {}}
    for labels in ("vote", "index"):
        runs_of = load_runs(a.table, labels)
        result["labels"][labels] = {}
        print(f"\nlabels={labels}")
        for name, w in CONFIGS.items():
            totals = {}
            for ds, runs in runs_of.items():
                s, ari = evaluate(runs, features_of(w))
                result["labels"][labels].setdefault(ds, {})[name] = {
                    "score": s.tolist(),
                    "ari": float(ari),
                }
                app = ds.split("_")[0]
                totals[app] = totals.get(app, 0) + s
                print(
                    f"  {name:11} {ds:26} held {s[0]}/{s[1]}  train {s[2]}/{s[3]}  "
                    f"R@1 {s[4]}/{s[5]}  ARI {ari:.2f}"
                )
            for app, s in totals.items():
                print(
                    f"  {name:11} TOTAL {app:20} held {s[0]}/{s[1]}  train {s[2]}/{s[3]}"
                )
    with open(a.out, "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
