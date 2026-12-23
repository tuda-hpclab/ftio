"""Helpers shared by the pa/ scripts."""

import contextlib
import io
import os
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np
from scipy.optimize import linear_sum_assignment

from ftio.modeling.phase_matcher import DESCRIPTOR_KINDS

ROOT = os.path.expanduser(os.environ.get("FTIO_SYNTHETIC", "~/synthetic"))


@contextlib.contextmanager
def quiet():
    """Hide FTIO's stdout and stderr."""
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        yield


def find_trace(ds: str, p: str) -> str | None:
    """Trace of rank count p in dataset folder ds (.json, or .jsonl for malleable runs)."""
    for ext in (".json", ".jsonl"):
        if os.path.exists(f"{ds}/{p}{ext}"):
            return f"{ds}/{p}{ext}"
    return None


def simplex(k: int, step: float) -> np.ndarray:
    """All weight vectors with k entries, >= 0, summing to k, on a grid of `step`."""
    n = round(1 / step)
    pts = [
        np.bincount(c, minlength=k) for c in combinations_with_replacement(range(k), n)
    ]
    return np.array(pts, dtype=float) * (k / n)


def as_features(feats: list[str], w) -> dict:
    """Feature dict for the matcher from descriptor names and weights."""
    return {f: (DESCRIPTOR_KINDS[f], float(x)) for f, x in zip(feats, w, strict=True)}


def homes(members: dict) -> dict:
    """label -> family, paired one-to-one by member counts (Hungarian).

    members: family -> list of labels. One family that holds several labels
    counts for only one of them.
    """
    labels = sorted({lab for ms in members.values() for lab in ms})
    fids = sorted(members)
    count = np.array([[Counter(members[f])[lab] for f in fids] for lab in labels])
    rows, cols = linear_sum_assignment(-count)
    return {
        labels[r]: fids[c] for r, c in zip(rows, cols, strict=True) if count[r, c] > 0
    }
