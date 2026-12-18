"""
Author: Ahmad Tarraf
Copyright (c) 2024-2026 TU Darmstadt, Germany
Version: 0.0.8
Date: Feb 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/FTIO/blob/main/LICENSE
"""

import numpy as np

from ftio.freq._stft_workflow import ftio_stft
from ftio.parse.args import parse_args


def test_ftio_stft_sequence():
    """Test that STFT returns a sequence of dominant frequencies when the signal is non-stationary."""
    fs = 100
    t = np.arange(0, 5, 1 / fs)
    # 5Hz for first half, 10Hz for second half
    bandwidth = np.zeros_like(t)
    bandwidth[: len(t) // 2] = np.sin(2 * np.pi * 5 * t[: len(t) // 2])
    bandwidth[len(t) // 2 :] = np.sin(2 * np.pi * 10 * t[len(t) // 2 :])

    args = parse_args(["-tr", "stft", "-e", "no"], "ftio")
    args.freq = fs

    prediction, _ = ftio_stft(args, bandwidth, t)

    # Should have multiple segments
    assert len(prediction.dominant_freq) > 1
    # Should find 5Hz and 10Hz
    assert any(np.isclose(prediction.dominant_freq, 5, atol=1))
    assert any(np.isclose(prediction.dominant_freq, 10, atol=1))


def test_ftio_stft_frequency_jump():
    """Test STFT tracking with a 50Hz to 120Hz jump, as per user example."""
    fs = 1000
    t = np.arange(0, 1.0, 1 / fs)
    # 50Hz for first half, 120Hz for second half
    bandwidth = np.sin(2 * np.pi * 50 * t) * (t < 0.5) + np.sin(2 * np.pi * 120 * t) * (
        t >= 0.5
    )

    args = parse_args(["-tr", "stft", "-e", "no"], "ftio")
    args.freq = fs

    prediction, _ = ftio_stft(args, bandwidth, t)

    # Check first half (around index 2-3 of STFT windows)
    # With fs=1000 and default nperseg=256, windows are ~0.25s wide
    assert any(
        np.isclose(
            prediction.dominant_freq[: len(prediction.dominant_freq) // 2], 50, atol=5
        )
    )
    # Check second half
    assert any(
        np.isclose(
            prediction.dominant_freq[len(prediction.dominant_freq) // 2 :], 120, atol=10
        )
    )


def test_ftio_stft_top_freqs():
    """Test that top_freqs is populated for STFT if n_freq is set."""
    fs = 100
    t = np.arange(0, 5, 1 / fs)
    bandwidth = np.sin(2 * np.pi * 5 * t)

    args = parse_args(["-tr", "stft", "-e", "no", "-n", "3"], "ftio")
    args.freq = fs

    prediction, _ = ftio_stft(args, bandwidth, t)

    assert "freq" in prediction.top_freqs
    assert len(prediction.top_freqs["freq"]) == 3


def _bursts(fs, phases, width=1.0, echo=0.0):
    """Burst train per phase (period, duration). `echo` adds a smaller second
    burst half a period later (e.g. a read after a write)."""
    t = np.arange(0, sum(d for _, d in phases), 1 / fs)
    b = np.zeros_like(t)
    t0 = 0.0
    for period, duration in phases:
        for s in np.arange(t0 + 1, t0 + duration - width, period):
            b[(t >= s) & (t < s + width)] = 1.0
            if echo:
                h = s + period / 2
                b[(t >= h) & (t < h + width)] = echo
        t0 += duration
    return t, b


def _stft_periods(t, b, fs, extra):
    args = parse_args(["-tr", "stft", "-e", "no"] + extra, "ftio")
    args.freq = fs
    prediction, _ = ftio_stft(args, b, t)
    return prediction, 1 / prediction.dominant_freq[1:]


def test_stft_peak_harmonic_acf_reports_the_period_not_its_harmonic():
    # Write burst plus a smaller read burst half a period later: the second
    # harmonic (3.15 s) is the tallest bin, the period is 6.3 s.
    fs = 10
    t, b = _bursts(fs, [(6.3, 600)], width=0.5, echo=0.6)
    _, tallest = _stft_periods(t, b, fs, ["--stft_window", "60s"])
    _, acf = _stft_periods(
        t, b, fs, ["--stft_window", "60s", "--stft_peak", "harmonic_acf"]
    )
    assert np.allclose(tallest, 3.15, rtol=0.05)
    assert np.allclose(acf, 6.3, rtol=0.1)


def test_stft_peak_harmonic_acf_keeps_a_correct_peak():
    fs = 10
    t, b = _bursts(fs, [(10, 400)])
    _, acf = _stft_periods(
        t, b, fs, ["--stft_window", "100s", "--stft_peak", "harmonic_acf"]
    )
    assert np.allclose(acf, 10, rtol=0.05)


def test_stft_window_rule_holds_two_cycles_of_the_longest_phase_period():
    fs = 10
    t, b = _bursts(fs, [(10, 200), (30, 300)])
    prediction, periods = _stft_periods(
        t, b, fs, ["--stft_window", "rule", "--stft_peak", "harmonic_acf"]
    )
    start, end = prediction.ranges[1]
    assert 2 * 30 <= end - start <= 300 / 1.9
    assert any(np.isclose(periods, 10, rtol=0.1))
    assert any(np.isclose(periods, 30, rtol=0.2))


def test_stft_step_sets_the_distance_between_windows():
    fs = 10
    t, b = _bursts(fs, [(10, 500)])
    coarse, _ = _stft_periods(t, b, fs, ["--stft_window", "50s"])
    fine, _ = _stft_periods(t, b, fs, ["--stft_window", "50s", "--stft_step", "0.5"])
    assert len(coarse.ranges) - 1 == 11
    assert len(fine.ranges) - 1 == 19


def test_stft_bytes_per_window():
    fs = 10
    t, b = _bursts(fs, [(10, 500)])
    prediction, _ = _stft_periods(t, b, fs, ["--stft_window", "50s"])
    assert len(prediction.bytes_per_window) == len(prediction.ranges)
    assert np.isclose(prediction.bytes_per_window[0], b.sum() / fs, rtol=0.01)
    assert np.allclose(prediction.bytes_per_window[1:], 5.0, atol=0.2)
