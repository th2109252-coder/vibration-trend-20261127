# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/th2109252-coder/vibration-trend-20261127/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/th2109252-coder/vibration-trend-20261127/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08):
a program that reads an irregularly sampled vibration series and reports
its underlying trend plus the start of any lasting or temporary change.

## Usage

`main.py` (Python 3.13, standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

```sh
python3 main.py
```

## Labels

- `sustained_rise` — the baseline keeps rising to the end of the series
  (linear, accelerating, two-stage, or slowing).
- `step_stable` — a persistent step up to a higher plateau.
- `spike_recovery` — a genuine multi-reading, multi-day elevation that
  then recovers fully or mostly toward the earlier baseline.
- `no_change` — the baseline is essentially unchanged; temporary effects
  alone do not count.
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a clear upward departure only at the very end with
  2–5 elevated readings inside 7 days (rules A/B/C).

For a change, `onset_time` is the estimated start of the departure;
otherwise it is `null`.

## Method

All change analysis runs in log-amplitude space, where level changes
are additive:

1. **Floor removal.** Readings logged during inactive periods form a
   well-separated low cluster in log space. A low cluster is accepted
   as floor only when its time pattern proves it — interleaved with
   active readings, sandwiched between similar active levels, a short
   active tail, or a long low prefix at a very large ratio — so a
   genuine low plateau before a step is never removed.
2. **Glitch / transient removal.** Isolated glitches and brief restart
   transients (short deviating runs that revert to the previous level)
   are dropped from the fitting set. They still count as active
   readings for the data-sufficiency rules.
3. **Insufficiency rules A and B** on the active readings.
4. **Change detection** on binned medians with segmented fits
   (flat/flat for a step, flat/rising for a rise), requiring a clear,
   persistent level shift; a spike backstop catches elevations the
   step/rise fits miss. The onset is refined on the raw points: the
   first sustained departure from the pre-change level, falling back
   to a frozen-model log-SSE split scan.
5. **Shape classification** of the post-onset segment: recovery toward
   the old baseline is a spike, a flattening plateau is a step,
   continued rise is a rise.
6. **Confirmation gates** (≥6 pre-onset readings spanning ≥10 days,
   ≥7 post-onset readings spanning ≥14 days); an unconfirmed departure
   is `no_change`, except a tail-only departure under rule C, which is
   `insufficient_data`.

Deterministic: no randomness, no wall-clock, no environment-dependent
behaviour — two runs write identical bytes.

## Validation

- Kit dev examples: **8/8 pass** (all five labels covered).
- Synthetic validation (62 generated cases across rises, steps, spikes,
  no-change, and insufficient A/B/C shapes, scored the way the kit
  checker scores): 32–38/62 depending on seed; median onset error
  ≈ 2.5–4.5 days. The synthetic generator is intentionally harsher
  than the kit's (random-walk operating levels, heavy tails, floor
  blocks, restart transients, sparse sampling).
- A 30,000-reading case runs in ~0.5 s (cap 1.2 s per case).
