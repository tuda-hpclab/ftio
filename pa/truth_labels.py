"""Truth names (A, B, ...) for detected phases, by index.

If a run has as many detected phases as true phases, phase i gets the name of
the i-th true phase; otherwise the run gets no labels. There is no time check,
because FTIO switches state late on some datasets.

The synthetic data is in $FTIO_SYNTHETIC (default ~/synthetic).

Usage: python pa/truth_labels.py [dataset ...]   (default: all synthetic_*)
"""

import glob
import json
import os
import sys
from dataclasses import dataclass

from common import ROOT, find_trace, quiet  # pa/ is on sys.path when run as a script

from ftio.modeling.phase_vector import PhaseVector, phase_vectors


@dataclass
class LabelledRun:
    ranks: int
    vectors: list[PhaseVector]
    truth: list[dict]  # true phases of the run, in time order
    names: list[str | None]  # one per vector; all None if skipped

    @property
    def labelled(self) -> bool:
        return len(self.vectors) == len(self.truth)


def label_run(vectors: list[PhaseVector], truth: list[dict]) -> list[str | None]:
    """Truth name per detected phase, by index; all None if the counts differ."""
    if len(vectors) != len(truth):
        return [None] * len(vectors)
    return [truth[v.phase_id]["phase"] for v in vectors]


def load_dataset(ds: str) -> list[LabelledRun]:
    """Detect and label the phases of every run of a dataset, in rank order.

    Args:
        ds: dataset folder, e.g. <ROOT>/synthetic_3states_repeated
            (its truth is read from <ds>_truth/).
    """
    runs = []
    truth_files = sorted(
        glob.glob(f"{ds}_truth/*.json"), key=lambda p: int(os.path.basename(p)[:-5])
    )
    for tf in truth_files:
        p = os.path.basename(tf)[:-5]
        trace = find_trace(ds, p)
        if trace is None:
            continue
        with open(tf) as fh:
            truth = json.load(fh)["phases"]
        with quiet():
            vectors = phase_vectors(trace)
        runs.append(LabelledRun(int(p), vectors, truth, label_run(vectors, truth)))
    return runs


def main() -> None:
    names = sys.argv[1:] or sorted(
        os.path.basename(d)[:-6] for d in glob.glob(f"{ROOT}/synthetic_*_truth")
    )
    kept = total = 0
    for name in names:
        runs = load_dataset(f"{ROOT}/{name}")
        print(f"\n{name.replace('synthetic_', '')}")
        for r in runs:
            order = "".join(ph["phase"] for ph in r.truth)
            if r.labelled:
                got = " ".join(
                    f"{v.phase_id}:{n}" for v, n in zip(r.vectors, r.names, strict=True)
                )
                print(f"  p={r.ranks:<3} truth {order:6} labelled  {got}")
            else:
                print(
                    f"  p={r.ranks:<3} truth {order:6} skipped   "
                    f"{len(r.vectors)} detected, {len(r.truth)} true"
                )
        kept += sum(r.labelled for r in runs)
        total += len(runs)
    print(f"\nlabelled runs: {kept}/{total}")


if __name__ == "__main__":
    main()
