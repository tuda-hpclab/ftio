"""
Fit one Extra-P model per phase family from several runs of an application.

Author: Albani Alvarado Mauriello
Copyright (c) 2024-2026 TU Darmstadt, Germany
Date: October 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/FTIO/blob/main/LICENSE
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import textwrap
import warnings
from collections import defaultdict

from rich.console import Console
from rich.table import Table

from ftio.modeling.alignment_matcher import AlignmentMatcher
from ftio.modeling.assignment_matcher import AssignmentMatcher
from ftio.modeling.family_quality import (
    MAX_OFF_TREND,
    MIN_MARGIN,
    holdout_error,
    off_trend,
    unclear_match,
)
from ftio.modeling.phase_matcher import (
    DESCRIPTOR_KINDS,
    NEW_FAMILY,
    NOT_CLEAN,
    Match,
    PhaseFamily,
    PhaseMatcher,
    parse_features,
)
from ftio.modeling.phase_vector import phase_vectors
from ftio.parse.ftio_to_extrap import build_experiment, fit_models
from ftio.parse.helper import print_info
from ftio.parse.record import Record

# same folder rules as Scales.load_setup, which cannot be used here as it merges
# all traces of a folder into one signal
TRACE_EXTENSIONS = (".json", ".jsonl", ".msgpack", ".darshan", ".txt")
SKIP_FILES = ("scale.jsonl", ".call.txt")
SKIP_FOLDERS = ("io_results", "exported_images")

# descriptors compared by default. The period is not clean (see NOT_CLEAN), but
# this set matches best; print_warnings tells the user
DEFAULT_FEATURES = ("read_fraction", "relative_volume", "period")

MIN_FIT_POINTS = 5  # below this, Extra-P's fit is not reliable

# test error from which a model gets a warning, and from which it is useless
BAD_ERROR = 0.25
USELESS_ERROR = 0.50

# one per family, repeated if there are more; cyan is for labels, yellow and red
# mark problems
FAMILY_COLORS = ("magenta", "green", "blue")

# descriptor -> (Extra-P metric, unit for printing, value of a PhaseVector)
DESCRIPTORS = {
    "period": ("Time (s)", "s", lambda v: v.period),
    "frequency": ("Frequency (Hz)", "Hz", lambda v: v.frequency),
}

console = Console()


def find_traces(paths: list[str]) -> list[str]:
    """Expand folders into their trace files; every trace is one run."""
    traces = []
    for path in paths:
        if os.path.isdir(path) and not path.rstrip("/").endswith("_text"):
            for root, _, files in os.walk(path):
                if any(folder in root for folder in SKIP_FOLDERS):
                    continue
                traces += [
                    os.path.join(root, file)
                    for file in sorted(files)
                    if file.endswith(TRACE_EXTENSIONS) and file not in SKIP_FILES
                ]
        else:  # a file, or a Recorder folder
            traces.append(path)
    return traces


def family_name(family_id: int) -> str:
    """A family's name in its color, the same in all sections."""
    color = FAMILY_COLORS[family_id % len(FAMILY_COLORS)]
    return f"[{color}]family_{family_id}[/]"


def print_note(text: str, warn: bool = False) -> None:
    """An indented text, in yellow with a "!" if the user should look at it."""
    lines = textwrap.wrap(text, width=console.width - 3)
    mark = "[bold]![/]" if warn else " "
    style = "yellow" if warn else "dim"
    for i, line in enumerate(lines):
        start = mark if i == 0 else " "
        console.print(f"{start} {line}", style=style, highlight=False)


def print_header(
    ranks: list[int], n_families: int, matched_on: str, matcher: str | None
) -> None:
    """The runs, and what their phases were matched on."""
    low, high = min(ranks), max(ranks)
    lines = [
        ("Runs", f"{len(ranks)}, {f'{low} to {high}' if low != high else low} ranks"),
        ("Phase families", n_families),
        ("Matched on", matched_on),
    ]
    if matcher is not None:
        lines.append(("Matcher", matcher))
    for label, text in lines:
        console.print(f"[cyan]{label}:[/] {text}", highlight=False)


def cost_text(m: Match) -> str:
    """The matching cost of a phase, or why it has none."""
    if m.case == NEW_FAMILY:
        return "new"
    repeat = " repeat" if m.phase.same_as is not None else ""
    return f"{m.cost:.3f}{repeat}"


def print_matching(rows: list[tuple[int, list[Match]]], costs: bool) -> None:
    """One line per run: the family of each phase, in time order."""
    n_phases = max(len(found) for _, found in rows)
    head = " -> ".join(f"phase {i}" for i in range(n_phases))
    console.print(f"\n[cyan]Matching:[/] [dim]{head}[/]", highlight=False)
    for ranks, found in rows:
        lines, used = [""], 0  # a long run continues below its first phase
        for i, m in enumerate(found):
            cost = f" ({cost_text(m)})" if costs else ""
            arrow = " -> " if i < len(found) - 1 else ""
            size = len(f"family_{m.family_id}{cost}{arrow.rstrip()}")
            if used and used + size > console.width - 13:
                lines.append("")
                used = 0
            lines[-1] += f"{family_name(m.family_id)}[dim]{cost}{arrow}[/]"
            used += size + 1
        for i, line in enumerate(lines):
            start = f"[dim]{ranks:>4} ranks[/]   " if i == 0 else " " * 13
            console.print(f"{start}{line}", highlight=False)
    if costs:
        print_note(
            "In brackets: matching cost, lower is closer. new = first phase of a family."
        )
        if any(cost_text(m).endswith("repeat") for _, found in rows for m in found):
            print_note("repeat = compared with the phase it repeats in the same run.")


def print_match_checks(
    rows: list[tuple[int, list[Match]]], matches: dict[int, list[Match]], verbose: bool
) -> None:
    """Is the matching good? Missing families, clearest doubt, bytes per rank."""
    missing = []
    for f in matches:
        at = [str(r) for r, found in rows if f not in {m.family_id for m in found}]
        if at:
            unit = "" if missing else " ranks"
            missing.append(f"family_{f} at {'/'.join(at)}{unit}")
    if missing:
        print_note(f"Not found: {', '.join(missing)}.")

    fine = []  # joined to one line
    closest = unclear_match([m for found in matches.values() for m in found])
    if closest is not None:  # only the assignment matcher has margins
        text = f"Least certain: family_{closest.family_id}, margin {closest.margin:.2f}"
        if closest.margin < MIN_MARGIN:
            v = closest.phase
            text += f" (unclear, check phase {v.phase_id} at {v.ranks} ranks)"
            print_note(f"{text}.", True)
        else:
            fine.append(f"{text}.")
        if verbose:
            lowest = {f: unclear_match(found) for f, found in matches.items()}
            each = [f"family_{f} {m.margin:.2f}" for f, m in lowest.items() if m]
            fine = [f"Lowest margins: {', '.join(each)}."]

    off = {f: off_trend([m.phase for m in found]) for f, found in matches.items()}
    bad = [f"family_{f}" for f, o in off.items() if o is not None and o > MAX_OFF_TREND]
    unknown = [f"family_{f}" for f, o in off.items() if o is None]
    if bad:
        print_note(f"Bytes per rank do not fit in {', '.join(bad)}.", True)
    elif len(unknown) < len(off):
        rest = f", not checked in {', '.join(unknown)}" if unknown else ""
        fine.append(
            f"Bytes per rank fit in every {'other ' * bool(unknown)}family{rest}."
        )
    if unknown and (bad or len(unknown) == len(off)):
        fine.append(f"Bytes per rank not checked in {', '.join(unknown)}.")
    if fine:
        print_note(" ".join(fine))


def short_formula(function, digits: int = 4) -> str:
    """An Extra-P function with fewer digits, without "+ -" and "^(1)"."""

    def short(number: re.Match) -> str:
        value = float(number[0])
        return f"{value:.{digits}g}"

    text = re.sub(r"\d+\.?\d*(e[+-]?\d+)?", short, str(function))
    text = text.replace("+ -", "- ").replace("^(1)", "")
    return re.sub(r"\^\((\d+)\)", r"^\1", text)


def print_family_models(
    models: dict[int, dict[str, object]],
    checks: dict[int, tuple[list[int], int, float] | None],
    predict: list[int],
    verbose: bool,
) -> None:
    """One table row per model: function, predicted values and test error."""
    table = Table(show_header=True, header_style="bold cyan", title="Phase models")
    table.add_column("Family", no_wrap=True)
    if verbose:
        table.add_column("Model", no_wrap=True)
    table.add_column("Function" if verbose else "Period (s)", overflow="fold")
    table.add_column("aR2", justify="right", no_wrap=True)
    for p in predict:
        table.add_column(f"p={p}", justify="right", no_wrap=True)
    table.add_column("Test error", justify="right", no_wrap=True)
    for f, fitted in models.items():
        check = checks[f]
        if check is None:
            error = "[dim]-[/]"
        else:
            error = f"{100 * check[2]:.0f} %"
            error = f"[bold yellow]{error}[/]" if check[2] >= BAD_ERROR else error
        for name, model in fitted.items():
            if not verbose and name != "period":
                continue
            unit = DESCRIPTORS[name][1]
            function = model.hypothesis.function
            values = [function.evaluate(p) for p in predict]
            table.add_row(
                family_name(f),
                *([f"{name} ({unit})"] if verbose else []),
                short_formula(function, 5 if verbose else 4),
                f"{model.hypothesis.AR2:.3f}",
                *[f"{y:.2f}" if y >= 1 else f"{y:.3g}" for y in values],
                error if name == "period" else "",  # only the period is tested
            )
    console.print()
    console.print(table)
    print_note("p = ranks. aR2: how well the model fits the runs, 1 is best.")
    tested = sorted({c[1] for c in checks.values() if c is not None})
    if tested:
        print_note(
            f"Test error: the largest run ({'/'.join(map(str, tested))} ranks), "
            "predicted from the smaller ones."
        )
    if any(c is None for c in checks.values()):
        print_note("- = not tested, too few rank counts.")


def print_warnings(
    not_clean: list[str],
    families: dict[int, PhaseFamily],
    checks: dict[int, tuple[list[int], int, float] | None],
    predict: list[int],
) -> None:
    """What limits the use of the models."""
    notes = []

    def add(text: str, warn: bool = False) -> None:
        notes.append((text, warn))

    if not_clean == ["period"]:
        add(
            "Models are for comparison only: period was used for matching and is modeled.",
            True,
        )
    elif not_clean:
        reasons = "; ".join(f"{f} {NOT_CLEAN[f]}" for f in not_clean)
        add(f"Models are for comparison only: {reasons}.", True)
    if not_clean:
        names = " and ".join(not_clean)
        add(f"To judge the models, run again without {names} as a matching feature.")
    for f, check in checks.items():
        if check is not None and check[2] >= BAD_ERROR:
            what = f"p={','.join(map(str, predict))} value" if predict else "model"
            what += "s" if len(predict) > 1 else ""
            rough = check[2] < USELESS_ERROR
            advice = (
                f"Treat its {what} as rough" if rough else f"Do not rely on its {what}"
            )
            add(
                f"family_{f} misses the {check[1]}-rank run by {100 * check[2]:.0f} %. "
                f"{advice}.",
                True,
            )
    few = [
        f"family_{f}" for f, fam in families.items() if len(fam.ranks) < MIN_FIT_POINTS
    ]
    if few:
        add(
            f"Fitted on fewer than the {MIN_FIT_POINTS} recommended rank counts: "
            f"{', '.join(few)}.",
            True,
        )
    n_fitted = {len(c[0]) for c in checks.values() if c is not None}
    if n_fitted and min(n_fitted) < MIN_FIT_POINTS:
        n = "/".join(map(str, sorted(k for k in n_fitted if k < MIN_FIT_POINTS)))
        some = "The" if max(n_fitted) < MIN_FIT_POINTS else "Some"
        add(
            f"{some} tests rest on fits with {n} rank counts, fewer than the "
            f"{MIN_FIT_POINTS} recommended.",
            True,
        )
    if notes:
        console.print()
    for text, warn in notes:
        print_note(text, warn)


def main(args: list[str] = sys.argv) -> None:
    """Match the phases of several runs and model each family's period.

    Args:
        args (list[str]): arguments passed from command line
    """
    parser = argparse.ArgumentParser(
        prog="phase_model",
        description="Fit one Extra-P model per phase family from several runs.",
        epilog="All other options are passed to FTIO and must come after the "
        "files, e.g.: phase_model traces/ --pa-period-ratio 2.5",
    )
    parser.add_argument("files", nargs="+", help="traces or folders, one trace per run")
    parser.add_argument(
        "--allow-negative-exponents",
        "--allow_negative_exponents",
        dest="allow_negative_exponents",
        action="store_true",
        help="allow p^(-x) terms, needed for strong scaling",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="also print the match costs and the full period and frequency models",
    )
    parser.add_argument(
        "--predict", type=int, nargs="+", default=[], help="rank counts to predict"
    )
    parser.add_argument(
        "-m",
        "--mode",
        default=None,
        help="I/O mode to analyze, as in FTIO (e.g. write_sync, read_sync); "
        "default: all read and write modes combined",
    )
    parser.add_argument(
        "--matcher",
        choices=("position", "alignment", "assignment"),
        default="assignment",
        help="match phases by index (all runs need the same phases), by alignment "
        "(same order in every run) or by assignment (any order, at most one phase "
        "per family and run)",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        metavar="NAME[:WEIGHT]",
        default=None,
        help="descriptors the alignment or assignment matcher compares, each with "
        "an optional weight (default 1.0), e.g. --features read_fraction "
        f"bytes_per_rank:0.5. Known: {', '.join(DESCRIPTOR_KINDS)}. "
        f"Default: {' '.join(DEFAULT_FEATURES)}",
    )
    parser.add_argument(
        "--recurrences",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="with --matcher assignment: a phase that repeats an earlier phase of "
        "its run (same rank count, similar period) joins that phase's family "
        "instead of being assigned on its own (default: on with assignment)",
    )
    parser.add_argument(
        "--run-shift",
        action="store_true",
        help="with --matcher assignment: if a run's phases cannot all be placed, "
        "compare its periods after one common factor (strong scaling between "
        "distant rank counts, e.g. 2 -> 32)",
    )
    parser.add_argument(
        "--trend",
        choices=("global", "local"),
        default="global",
        help="with --matcher assignment: how a family's rank-dependent descriptors "
        "(e.g. period) are extrapolated: one power law over all rank counts "
        "(global), or through the 2 nearest rank counts (local; follows strong "
        "scaling that flattens, needs only 2 rank counts)",
    )
    phase_model_args, ftio_args = parser.parse_known_args(
        args[1:]
    )  # the rest goes to FTIO
    print_info("Phase_model", False)

    non_default = {"recurrences": None, "run_shift": False, "trend": "global"}
    for flag, default in non_default.items():
        used_flag = getattr(phase_model_args, flag) != default
        if used_flag and phase_model_args.matcher != "assignment":
            option = "--" + flag.replace("_", "-")
            console.print(
                f"[red]--- Error --- [/]\n[red]-> {option} needs --matcher assignment.[/]"
            )
            sys.exit(1)

    if phase_model_args.recurrences is None:  # on by default, but only assignment has it
        phase_model_args.recurrences = phase_model_args.matcher == "assignment"

    features = parse_features(list(DEFAULT_FEATURES))
    if phase_model_args.features is not None:
        if phase_model_args.matcher == "position":
            console.print(
                "[red]--- Error --- [/]\n[red]-> --features needs --matcher "
                "alignment or assignment, the position matcher compares no descriptors.[/]"
            )
            sys.exit(1)
        try:
            features = parse_features(phase_model_args.features)
        except ValueError as e:
            console.print(f"[red]--- Error --- [/]\n[red]-> --features: {e}.[/]")
            sys.exit(1)
    if phase_model_args.mode is not None and phase_model_args.matcher != "position":
        single = [f for f in ("read_fraction", "relative_volume") if f in features]
        if single:  # with one I/O mode, they no longer tell phases apart
            console.print(
                f"[yellow]-m {phase_model_args.mode} analyzes one I/O mode only, "
                f"so {', '.join(single)} carry little information[/]"
            )
    not_clean = [f for f in features if f in NOT_CLEAN]
    if phase_model_args.matcher == "position":
        not_clean = []  # it compares no descriptors

    missing = [path for path in phase_model_args.files if not os.path.exists(path)]
    if missing:  # checked here, as FTIO's own message is hidden below
        console.print(f"[red]--- Error --- [/]\n[red]-> Could not open {missing}.[/]")
        sys.exit(1)

    traces = find_traces(phase_model_args.files)
    if not traces:
        console.print(
            f"[red]--- Error --- [/]\n[red]-> No traces found in {phase_model_args.files}.[/]"
        )
        sys.exit(1)

    runs = {}
    for trace in traces:
        with contextlib.redirect_stdout(io.StringIO()):  # hide FTIO's output
            runs[trace] = phase_vectors(trace, ftio_args, mode=phase_model_args.mode)

    # matching by position only works if every run has the same phases
    counts = [(os.path.basename(trace), len(run)) for trace, run in runs.items()]
    if phase_model_args.matcher == "position" and len({n for _, n in counts}) != 1:
        console.print(
            f"[red]--- Error --- [/]\n[red]-> Different number of phases per run: {counts}.[/]"
        )
        sys.exit(1)

    matchers = {
        "position": PhaseMatcher,
        "alignment": AlignmentMatcher,
        "assignment": AssignmentMatcher,
    }
    weights = {w for _, w in features.values()}
    if len(weights) == 1:
        used = ", ".join(features)
        if phase_model_args.verbose:
            used += f"  (weight {weights.pop():g} each)"
    else:
        used = ", ".join(f"{name} (weight {w:g})" for name, (_, w) in features.items())
    options = [phase_model_args.matcher]
    if phase_model_args.matcher == "position":
        matcher = PhaseMatcher()
        used = "position in the run"
    elif phase_model_args.matcher == "assignment":
        matcher = AssignmentMatcher(
            features=features,
            recurrences=phase_model_args.recurrences,
            run_shift=phase_model_args.run_shift,
            trend=phase_model_args.trend,
        )
        options += ["recurrences"] if phase_model_args.recurrences else []
        options += ["run shift"] if phase_model_args.run_shift else []
        options += ["local trend"] if phase_model_args.trend == "local" else []
    else:
        matcher = matchers[phase_model_args.matcher](features=features)
    matches = defaultdict(list)  # per family
    rows = []  # (rank count, matches) per run, for printing
    for run in sorted(runs.values(), key=lambda run: run[0].ranks):
        found = matcher.match_run(run)
        rows.append((run[0].ranks, found))
        for m in found:
            matches[m.family_id].append(m)
    verbose = phase_model_args.verbose
    print_header(
        [ranks for ranks, _ in rows],
        len(matcher.families),
        used,
        ", ".join(options) if verbose else None,
    )
    print_matching(rows, verbose and phase_model_args.matcher != "position")
    print_match_checks(rows, matches, verbose)

    models = {}  # family id -> descriptor -> Extra-P model
    checks = {}  # family id -> holdout_error
    for f, fam in matcher.families.items():
        records = [
            Record(v.ranks, f"family_{f}->{name}", metric, value(v))
            for v in fam.members
            for name, (metric, _, value) in DESCRIPTORS.items()
        ]
        with warnings.catch_warnings():  # print_warnings reports few rank counts
            warnings.simplefilter("ignore", UserWarning)
            warnings.filterwarnings("ignore", "divide by zero", RuntimeWarning)  # aR2
            fitted = fit_models(
                build_experiment(records), phase_model_args.allow_negative_exponents
            )
            models[f] = {c.name.split("->")[1]: m for (c, _), m in fitted.items()}
            checks[f] = holdout_error(
                fam.members, phase_model_args.allow_negative_exponents
            )

    print_family_models(models, checks, phase_model_args.predict, verbose)
    print_warnings(not_clean, matcher.families, checks, phase_model_args.predict)

    if not verbose:
        console.print(
            "\n[dim]Matching costs, frequency models and more digits: phase_model -v[/]"
        )


if __name__ == "__main__":
    main(sys.argv)
