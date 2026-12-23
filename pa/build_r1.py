"""Build the r1 development table: HACC-IO and IOR stage 1, repetition r1.

r1 only: r2 is the final test set and must not be read before the final
evaluation (pa/test_data_log.md). Options: FTIO_ARGS + EXTRA_ARGS
(--pa-method none, the campaign's setting); same row format as phase_table.

Usage: python pa/build_r1.py [--out pa/phase_table_r1.json]
"""

import argparse
import json
from datetime import datetime

import phase_table as pt  # pa/ is on sys.path when run as a script

R1 = (
    "hacc_2states_weak_r1",  # 96-3072, 96 ranks/node
    "hacc_2states_weak_16pn_r1",  # 2-64, 16 ranks/node
    "hacc_2states_strong_r1",
    "hacc_3states_weak_mixrw_r1",
    "ior_2states_weak_r1",  # 96-3072
    "ior_2states_weak_16pn_r1",  # 2-64
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="pa/phase_table_r1.json")
    a = parser.parse_args()

    rows, failed = [], []
    for ds in R1:
        assert ds.endswith("_r1"), "development set only"
        print(f"{ds}  {' '.join(pt.EXTRA_ARGS)}", flush=True)
        source = ds.split("_")[0]  # hacc / ior
        rows += pt.rows_of_dataset(source, f"{pt.EXPORT}/{ds}", pt.EXTRA_ARGS, failed)

    out = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "ftio_args": {
            "base": pt.FTIO_ARGS,
            "per_dataset": dict.fromkeys(R1, pt.EXTRA_ARGS),
        },
        "min_periods": pt.MIN_PERIODS,
        "failed": failed,
        "rows": rows,
    }
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print()
    pt.summary(rows, failed)
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
