"""
STFT workflow for FTIO. This module implements the
Short-Time Fourier Transform (STFT) processing pipeline used
by FTIO. It handles resampling of bandwidth time-series data, executes
the STFT analysis, and prepares prediction and analysis outputs in a
format compatible with the FTIO framework.

Author: Ahmad Tarraf
Copyright (c) 2024-2026 TU Darmstadt, Germany
Version: v0.1.0
Date: Feb 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ftio/blob/main/LICENSE
"""

import copy
import time
from argparse import Namespace

import numpy as np
from rich.console import Group
from rich.panel import Panel

from ftio.analysis.anomaly_detection import outlier_detection
from ftio.analysis.periodicity_analysis import new_periodicity_scores
from ftio.freq._analysis_figures import AnalysisFigures
from ftio.freq._dft_workflow import ftio_dft
from ftio.freq._stft import compute_stft
from ftio.freq.discretize import sample_data
from ftio.freq.helper import MyConsole
from ftio.freq.prediction import Prediction
from ftio.plot.plot_stft import plot_stft


def ftio_stft(
    args: Namespace,
    bandwidth: np.ndarray,
    time_stamps: np.ndarray,
    total_bytes: int = 0,
    ranks: int = 1,
    text: str = "",
    rank_sequence: np.ndarray | None = None,
    rank_sequence_time: np.ndarray | None = None,
) -> tuple[Prediction, AnalysisFigures]:
    """
    Performs a Short-Time Fourier Transform (STFT) on the sampled bandwidth data.

    Args:
        args (Namespace): The arguments passed to the function.
        bandwidth (np.ndarray): Bandwidth values.
        time_stamps (np.ndarray): Time points corresponding to the bandwidth values.
        total_bytes (int, optional): Total number of bytes transferred.
        ranks (int, optional): The number of ranks.
        text (str, optional): Additional text for output.
        rank_sequence (np.ndarray, optional): per-burst rank count -- only
            non-None when the source trace's rank count actually changed
            mid-run (malleability; see extract.get_time_behavior). Has its
            OWN time basis, `rank_sequence_time` -- it comes from a different
            granularity of the source data than `time_stamps`/`bandwidth`
            (see extract._rank_sequence), so it is matched to each STFT
            window by time range, not by index. Used to label each window
            with the rank count actually active during it, instead of the
            one constant `ranks` value for windows that don't match it.
        rank_sequence_time (np.ndarray, optional): time basis for
            `rank_sequence`, same length as it.

    Returns:
        tuple: (prediction, analysis_figures)
    """
    prediction = Prediction(args.transformation)
    analysis_figures = AnalysisFigures(args)
    console = MyConsole(verbose=args.verbose)

    #! Sample the bandwidth evenly spaced in time
    tik = time.time()
    console.print("[cyan]Executing:[/] Discretization\n")
    b_sampled, args.freq = sample_data(bandwidth, time_stamps, args)
    console.print(f"\n[cyan]Discretization finished:[/] {time.time() - tik:.3f} s")

    #! Perform STFT
    tik = time.time()

    # Determine window length (nperseg) in samples.
    stft_window = str(args.stft_window)
    use_rule = stft_window == "rule"
    if use_rule:
        nperseg = 0
    elif stft_window.endswith("s"):
        nperseg = int(float(stft_window[:-1]) * args.freq)
    else:
        nperseg = int(float(stft_window))

    if nperseg <= 0:
        # Automatically determine window size:
        # We aim for ~4 periods of the dominant frequency found via DFT
        # to get a balanced time-frequency representation.
        temp_args = copy.deepcopy(args)
        temp_args.engine = "no"
        temp_args.verbose = False
        temp_args.stft_window = "0"  # Avoid recursion
        temp_args.periodicity_detection = None  # Silence print in dft
        temp_prediction, _ = ftio_dft(
            temp_args, bandwidth, time_stamps, total_bytes, ranks
        )

        dominant_freq = temp_prediction.get_dominant_freq()
        if not np.isnan(dominant_freq) and dominant_freq > 0:
            # Calculate samples needed for 4 periods: 4 * (fs / freq)
            nperseg = int(4 * args.freq / dominant_freq)
            # If window is too small (e.g., less than 5 samples),
            # fallback to a reasonable default to avoid over-segmentation.
            if nperseg < 5:
                nperseg = max(len(b_sampled) // 4, 2)
                console.info(
                    f"[yellow]Window size too small ({int(4 * args.freq / dominant_freq)}) "
                    f"falling back to default ({nperseg} samples).[/]"
                )
        else:
            # If no dominant frequency found, use 1/4 of the trace
            nperseg = max(len(b_sampled) // 4, 2)

    # Ensure nperseg is valid (at least 2 samples, no more than total length)
    nperseg = min(max(nperseg, 2), len(b_sampled))

    # Center data to remove DC artifacts
    b_centered = b_sampled - np.mean(b_sampled)
    step_frac = float(getattr(args, "stft_step", 0.9))
    peak = getattr(args, "stft_peak", "max")

    if use_rule:
        nperseg = _rule_window(b_centered, args, nperseg, step_frac, peak, console)

    f, t_stft, Zxx, nstep, best_idx, conf_vals = _analyse_windows(
        b_centered, args, nperseg, step_frac, peak
    )
    console.print(
        f"[cyan]Executing:[/] {args.transformation.upper()} (window size: {nperseg}, "
        f"overlap: {nperseg - nstep})\n"
    )

    # Shift time to be absolute relative to trace start
    t_stft += time_stamps[0]
    t_start_trace = time_stamps[0]
    t_end_trace = time_stamps[-1]

    # Calculate magnitude
    amp_stft = np.abs(Zxx)
    amp_mean = np.mean(amp_stft, axis=1)

    #! Per-window dominant frequency (chosen in _analyse_windows)
    half_width = nperseg / (2 * args.freq)
    dominant_freqs = [f[k] for k in best_idx]
    amplitudes = [amp_stft[k, i] for i, k in enumerate(best_idx)]
    phases = [np.angle(Zxx[k, i]) for i, k in enumerate(best_idx)]
    ranges = []
    bytes_per_window = []
    for i in range(amp_stft.shape[1]):
        # Calculate window range and clip to trace bounds
        win_t_start = np.clip(t_stft[i] - half_width, t_start_trace, t_end_trace)
        win_t_end = np.clip(t_stft[i] + half_width, t_start_trace, t_end_trace)
        ranges.append([win_t_start, win_t_end])
        seg = b_sampled[i * nstep : i * nstep + nperseg]
        bytes_per_window.append(float(np.sum(seg)) / args.freq)

    #! Prepend the overall dominant frequency from amp_mean as the first entry
    best_idx_global = np.argmax(amp_mean[1:]) + 1
    # Global summary entry
    dominant_freqs.insert(0, f[best_idx_global])
    conf_vals.insert(0, 1.0)  # Use 100% confidence for the primary global result
    amplitudes.insert(0, amp_mean[best_idx_global])
    phases.insert(0, np.angle(np.mean(Zxx[best_idx_global, :], axis=0)))
    ranges.insert(0, [t_start_trace, t_end_trace])
    bytes_per_window.insert(0, float(np.sum(b_sampled)) / args.freq)

    #! Per-window rank count, only when the trace's rank count actually
    #! varies (malleability) -- otherwise leave it empty and let consumers
    #! fall back to the constant `ranks` scalar. rank_sequence has its own
    #! time basis (rank_sequence_time), not time_stamps -- see docstring.
    ranks_per_window: list[int] = []
    if (
        rank_sequence is not None
        and rank_sequence_time is not None
        and len(rank_sequence) == len(rank_sequence_time)
        and len(rank_sequence) > 0
        and len(np.unique(rank_sequence)) > 1
    ):
        rank_sequence = np.asarray(rank_sequence)
        rank_sequence_time = np.asarray(rank_sequence_time)
        for win_t_start, win_t_end in ranges:
            mask = (rank_sequence_time >= win_t_start) & (rank_sequence_time <= win_t_end)
            if np.any(mask):
                values, counts = np.unique(rank_sequence[mask], return_counts=True)
                ranks_per_window.append(int(values[np.argmax(counts)]))
            else:
                ranks_per_window.append(ranks)

    #! Assign data to prediction (global summary + windows)
    prediction.dominant_freq = np.array(dominant_freqs)
    prediction.conf = np.array(conf_vals)
    prediction.amp = np.array(amplitudes)
    prediction.phi = np.array(phases)
    prediction.t_start = t_start_trace
    prediction.t_end = t_end_trace
    prediction.freq = args.freq
    prediction.ranks = ranks
    prediction.ranks_per_window = np.array(ranks_per_window)
    prediction.bytes_per_window = bytes_per_window
    prediction.total_bytes = total_bytes
    prediction.n_samples = len(b_sampled)
    prediction.ranges = np.array(ranges)

    # Save up to n_freq from the top candidates based on amp_mean
    if args.n_freq > 0:
        n = len(amp_mean)
        arr = amp_mean[0 : int(np.ceil(n / 2))]
        top_candidates = np.argsort(-arr)  # from max to min
        n_freq = int(min(len(arr), args.n_freq))

        # Approximate phase for global frequencies from the mean complex spectrum
        phi_global = np.angle(np.mean(Zxx, axis=1))

        prediction.top_freqs = {
            "freq": f[top_candidates[0:n_freq]],
            "conf": np.zeros(n_freq),  # Global confidence is not available
            "periodicity": np.zeros(n_freq),
            "amp": amp_mean[top_candidates[0:n_freq]],
            "phi": phi_global[top_candidates[0:n_freq]],
        }

    periodicity_score = new_periodicity_scores(amp_mean, b_sampled, prediction, args)

    if getattr(args, "burst_width", False):
        from ftio.freq.duty_cycle import estimate_burst_widths
        from ftio.plot.plot_burst_width import plot_burst_width

        prediction.burst_widths = estimate_burst_widths(
            b_sampled, prediction, getattr(args, "burst_energy_fraction", 0.95)
        )
        analysis_figures.add_figure(
            [
                plot_burst_width(
                    prediction, b_sampled, getattr(args, "burst_energy_fraction", 0.95)
                )
            ],
            "burst_width",
        )

    #! Prepare for plotting
    if any(x in args.engine for x in ["mat", "plot"]):
        console.print(f"Generating {args.transformation.upper()} Plot\n")
        # STFT Spectrogram and Reconstruction Plots
        figs = plot_stft(
            args, prediction, b_sampled, args.freq, stft_data=(f, t_stft, Zxx)
        )
        if figs:
            analysis_figures.add_figure(figs, "stft")

        # Reuse AnalysisFigures for frequency spectrum plot
        t_sampled = t_start_trace + np.arange(len(b_sampled)) / args.freq
        analysis_figures.set_bulk(
            args,
            bandwidth,
            time_stamps,
            b_sampled,
            t_sampled,
            f,
            amp_mean,
            None,
            None,  # No global confidence available
            ranks,
        )
        if any(x in args.engine for x in ["mat", "plot"]) and args.runtime_plots:
            analysis_figures.show()
        console.print(" --- Done --- \n")

    text = Group(text, periodicity_score)

    console.print(
        Panel.fit(
            text,
            style="white",
            border_style="cyan",
            title=args.transformation.upper(),
            title_align="left",
        )
    )
    console.print(
        f"\n[cyan]{args.transformation.upper()} finished:[/] {time.time() - tik:.3f} s"
    )

    return prediction, analysis_figures


def _noverlap(n_samples: int, nperseg: int, step_frac: float) -> int:
    """Overlap so that equal windows, about `step_frac * nperseg` apart, cover
    the whole trace without padding."""
    if n_samples <= nperseg:
        return 0
    n_windows = int(np.ceil((n_samples - nperseg) / (nperseg * step_frac))) + 1
    if n_windows <= 1:
        return 0
    nstep = max((n_samples - nperseg) // (n_windows - 1), 1)
    return nperseg - nstep


def _analyse_windows(
    b_centered: np.ndarray, args: Namespace, nperseg: int, step_frac: float, peak: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, list[int], list[float]]:
    """STFT plus the dominant frequency bin and its confidence per window.

    peak="max" keeps the tallest outlier bin. peak="harmonic_acf" then lets the
    autocorrelation choose between that bin and its subharmonics, so a strong
    harmonic of a narrow burst train is not reported as the period.
    """
    noverlap = _noverlap(len(b_centered), nperseg, step_frac)
    f, t_stft, Zxx = compute_stft(
        b_centered,
        args.freq,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    amp = np.abs(Zxx)
    nstep = nperseg - noverlap

    # No plots for the per-window outlier detection
    engine, args.engine = args.engine, "no"
    best_idx, conf_vals = [], []
    for i in range(amp.shape[1]):
        d_idx, d_conf, _ = outlier_detection(amp[:, i], f, args)
        cand = [idx for idx in d_idx if idx > 0]  # exclude DC
        if cand:
            k = cand[int(np.argmax(amp[cand, i]))]
        else:
            k = int(np.argmax(amp[1:, i]) + 1)
        if peak == "harmonic_acf":
            seg = b_centered[i * nstep : i * nstep + nperseg]
            k = _harmonic_acf_peak(amp[:, i], f, k, seg, args.freq)
        best_idx.append(k)
        conf_vals.append(d_conf[k - 1] if cand and k - 1 < len(d_conf) else 0)
    args.engine = engine
    return f, t_stft, Zxx, nstep, best_idx, conf_vals


def _harmonic_acf_peak(
    amp: np.ndarray, f: np.ndarray, k: int, seg: np.ndarray, fs: float
) -> int:
    """Pick between bin k and its subharmonics k/2, k/3, k/4 by autocorrelation.

    Narrow I/O bursts put nearly equal peaks at f0, 2 f0, 3 f0, ..., so the
    tallest bin is often a harmonic. A subharmonic is a candidate if it carries
    at least 20 % of bin k's amplitude and the window holds two of its cycles.
    The autocorrelation of the window peaks at the true period and not at a
    fraction of it, so the candidate with the highest value there wins.
    """
    df = f[1] - f[0]
    window = len(seg) / fs
    pool = [k]
    for m in (2, 3, 4):
        j0 = int(round(k / m))
        js = [j for j in (j0 - 1, j0, j0 + 1) if j >= 1]
        if not js:
            continue
        j = max(js, key=lambda i: amp[i])
        if j * df * window >= 2.0 and amp[j] >= 0.2 * amp[k]:
            pool.append(j)
    if len(pool) == 1:
        return k

    x = seg - np.mean(seg)
    acf = np.correlate(x, x, "full")[len(x) - 1 :]
    if acf[0] <= 0:
        return k
    acf = acf / acf[0]

    def score(i: int) -> float:
        lag = fs / f[i]
        lo, hi = int(lag * 0.93), min(int(np.ceil(lag * 1.07)), len(acf) - 1)
        return float(acf[lo : hi + 1].max()) if lo <= hi else -1.0

    return max(pool, key=score)


def _rule_window(
    b_centered: np.ndarray,
    args: Namespace,
    nperseg: int,
    step_frac: float,
    peak: str,
    console: MyConsole,
) -> int:
    """Window length from the phase rule: W >= 2 x the longest period.

    A phase shows up as a run of at least two consecutive windows with a
    similar period; a single window that straddles two phases reports a
    meaningless slow "period" and is ignored. Starting from a window of a third
    of the trace, W is set to 2.1 x the longest phase period (the lower bound
    plus 5 % margin) and the trace is analysed again, until W repeats: every
    phase stays measurable with the finest time resolution. The upper bound,
    shortest phase / (1 + step), is only checked and reported.
    """
    fs = args.freq
    # Start large: a window shorter than a period shows only its harmonics,
    # which look like valid short periods, so a too-short window cannot be
    # detected from below. From above, long periods are visible.
    nperseg = max(len(b_centered) // 3, nperseg, 2)
    seen = []
    for _ in range(10):
        periods, active, _ = _window_periods(b_centered, args, nperseg, step_frac, peak)
        phases = _phase_runs(periods, active)
        if not phases:
            break
        seen.append(nperseg)
        new = int(np.ceil(2.1 * max(p for _, p in phases) * fs))
        new = min(max(new, 2), len(b_centered))
        if new in seen:
            nperseg = max(new, nperseg)
            break
        nperseg = new

    periods, active, nstep = _window_periods(b_centered, args, nperseg, step_frac, peak)
    phases = _phase_runs(periods, active)
    W = nperseg / fs
    if phases:
        longest = max(p for _, p in phases)
        shortest = (min(n for n, _ in phases) - 1) * nstep / fs + W
        upper = shortest / (1 + step_frac)
        console.print(
            f"[cyan]STFT window from rule:[/] {W:.1f} s (longest phase period "
            f"{longest:.1f} s); upper bound shortest phase / {1 + step_frac:.1f} = "
            f"{upper:.1f} s\n"
        )
        if upper < W:
            console.info(
                f"[yellow]STFT rule: window {W:.1f} s exceeds the upper bound "
                f"{upper:.1f} s; the shortest phase may not get a window of its own.[/]"
            )
    return nperseg


def _window_periods(
    b_centered: np.ndarray, args: Namespace, nperseg: int, step_frac: float, peak: str
) -> tuple[np.ndarray, np.ndarray, int]:
    """Period per window, which windows carry I/O, and the window step."""
    f, _, Zxx, nstep, best_idx, _ = _analyse_windows(
        b_centered, args, nperseg, step_frac, peak
    )
    amp_max = np.abs(Zxx).max(axis=0)
    active = amp_max >= 0.05 * amp_max.max()
    return 1 / f[best_idx], active, nstep


def _phase_runs(periods: np.ndarray, active: np.ndarray) -> list[tuple[int, float]]:
    """(length, median period) of each run of >= 2 consecutive active windows
    whose periods stay within 15 % of the run's first window."""
    runs, i, n = [], 0, len(periods)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i + 1
        while j < n and active[j] and abs(periods[j] - periods[i]) <= 0.15 * periods[i]:
            j += 1
        if j - i >= 2:
            runs.append((j - i, float(np.median(periods[i:j]))))
        i = j
    return runs
