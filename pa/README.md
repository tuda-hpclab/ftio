# Phase matching: self-supervised weights

Scripts for choosing the feature weights of the phase matcher without labels.
Labels are only used to score the result. Run them from the repository root,
e.g. `python pa/ssl_eval.py`.

## Pipeline

| step | script | output |
|---|---|---|
| phase table, synthetic data | `phase_table.py` | `phase_table.json` |
| phase table, HACC-IO / IOR r1 (development set) | `build_r1.py` | `phase_table_r1.json` |
| augmented views | `augment.py` | (used by `ssl_train.py`) |
| InfoNCE on simulated scaling | `ssl_train.py` | `ssl_train.json` |
| InfoNCE on the teacher's pairs | `ssl_teacher.py` | `ssl_teacher.json` |
| agreement with the teacher | `ssl_agreement.py` | `ssl_agreement.json` |
| teacher plus extra descriptors | `ssl_student.py` | `ssl_student.json` |
| scoring of any weights | `ssl_eval.py` | (printed) |

Older baselines that the scripts above build on: `holdout_eval.py`,
`feature_sweep.py`, `truth_labels.py`. Shared helpers are in `common.py`.

HACC-IO and IOR are test data. What was seen of them, and the frozen setup
for the final test, are logged in `test_data_log.md`.

## Status of the methods

Numbers from the tables rebuilt on 2026-12-23 with the new `FTIO_ARGS` (window
rule, harmonic_acf, step 0.35, period and volume ratio 2.5). Synthetic data,
leave one dataset out, vote labels; weights are read_fraction,
relative_volume, period, chosen on all 13 datasets.

| method | weights | held | train | ARI | R@1 |
|---|---|---|---|---|---|
| hand weights | 1, 1, 1 | 37/37 | 176/176 | 1.00 | 196/213 |
| `ssl_train.py` | 0, 0, 3 | 34/37 | 155/176 | 0.81 | 183/213 |
| `ssl_teacher.py` | 0, 1.50, 1.50 | 34/37 | 176/176 | 0.97 | 195/213 |
| `ssl_agreement.py`, centre | 2.25, 0, 0.75 | 37/37 | 176/176 | 1.00 | 191/213 |

- `ssl_train.py` is the only method that is contrastive on augmented views. It
  collapses onto period alone: once the common shift is removed, log_period
  has almost no noise (about 0.026) and relative_volume has 0.14, so period
  always wins, for any tau from 0.03 to 1. Training removes the common shift,
  but the scoring matcher runs with `run_shift` off; with `run_shift` and
  `trend="local"` the period-only weights reached held 34/36 (old tables, not
  rerun). Tried and dropped.
- `ssl_teacher.py`, `ssl_student.py` and `ssl_agreement.py` learn from the
  hand-weight matcher's decisions (self-training), not from augmented views.
- No learned weights beat the hand weights: the agreement centre matches
  equally well but is lower in R@1, and 106 of 231 grid points tie.
- The final test (r2, 2026-12-09) used the weights frozen before the rebuild.
  Its main configuration is the hand weights (1, 1, 1), compared against
  `ssl_teacher.py` (1.2, 0.15, 1.65), `ssl_agreement.py` (centre 2.10, 0, 0.90),
  `ssl_student.py` (1, 1, 1 plus request_size 0.5), and rf+rv+request_size
  as a clean cross-check. See `test_data_log.md`.

## Phase table

- Datasets: the 11 of the first baseline (`phase_table_synthetic11.json`)
  plus the two 3-state strong-scaling datasets, so strong scaling is not a
  single dataset. The `*_ts` folders are left out until their FTIO options
  are known.
- `usable` drops the short stubs at a run's end (e.g. 0.2 s): their period is
  fine but their relative_volume is ~0. It does not filter by window count,
  because 1-window phases have accurate periods on synthetic data. With
  boundaries at the window start no such stub is left: all 213 synthetic
  phases are usable (with boundaries at the window end: 176 of 210).
- The tables of 2026-12-09 (boundaries at the window end) are kept as
  `phase_table_2026-12-09.json` and `phase_table_r1_2026-12-09.json`.
  `phase_table_synthetic11.json` and the r2 table also use the old boundaries.
- `period_step_sd`: a window of length T resolves the frequency 1/T, so the
  period moves in log steps of about period / T. A uniform error within one
  step has sd = step / sqrt(12). Median over the phase's windows.

## Where the augmentation constants come from

All values are measured on synthetic data only (2026-12-05). Labels were
used for these measurements, never in training.

Jitter (`JITTER_SD`): residual sd of each feature against what the matcher
expects from the other runs of the family (median for the shares, period
trend for log_period), divided by sqrt(2), so two views differ by about one
residual.

| feature | residual sd | / sqrt(2) | used |
|---|---|---|---|
| read_fraction | 0.005 | 0.004 | 0.01 (floor) |
| relative_volume | 0.199 | 0.141 | 0.14 |
| log_period | 0.137-0.149 | 0.10 | 0.10 |

relative_volume was off because phase boundaries came late: each phase took
part of the next one's bytes. Its bias (+0.12) is not modelled, only its
spread.

These values were measured with the old boundaries and are not re-measured
yet. The spread of relative_volume around its family's median in the other
runs is now about 30% smaller (sd 0.183 -> 0.129), so 0.14 is probably too
large.

Simulated scaling (`scale_view`), from pairs of synthetic runs:

- `LOG2_K = (1, 5)`: k = 2 ... 32, as between the runs of one dataset.
- `ALPHA = (-0.3, 1.0)`: weak scaling -0.11 ... -0.16 per dataset (periods
  grow slightly with p), strong ~0.8 (0.41 ... 0.96).
- `EPS_SD = 0.01`: the residual grows ~0.01 per log k.
- `SCALE_JITTER_SD["log_period"] = 0.026`: median `period_step_sd` of the
  synthetic phases, used for phases without one. Measured with the old FTIO
  settings; it is 0.048 with the new ones, not updated yet. `JITTER_SD`'s 0.10 is not
  used here because it includes the trend's shape error.

The scripts that measured these values (`trend_residual.py`,
`scale_realism.py`, `window_spread.py`) are not committed.
