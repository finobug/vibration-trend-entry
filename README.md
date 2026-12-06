[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/finobug/vibration-trend-entry/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/finobug/vibration-trend-entry/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Entry for [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) on make.fun.

`main.py` (Python 3.13, standard library only) reads an irregularly sampled
vibration series (`timestamps` + `values`) and writes `{"label",
"onset_time"}`. It classifies the trend as `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and
estimates the onset of any change in days.

Method (log10 amplitude space; all genuine changes are upward):

- **Glitch + floor split.** Isolated single-reading glitches are flagged
  against their neighbours. Low "floor" readings (inactive periods) are
  flagged when readings at least 0.5 log10 higher exist on both sides,
  including a leading-floor pass for a low level that opens the series.
- **Rules A/B.** Fewer than 15 active readings, or an active span under
  14 days, is `insufficient_data` regardless of shape.
- **Baseline.** 75th percentile of active readings in the first 10 days
  (extended to 20 days if sparse), resistant to leading low levels.
- **Spike scan.** A run of 4+ active readings above baseline + 0.15,
  spanning 2+ days with a peak above +0.20, whose following readings
  recover to within 0.15 of baseline, is `spike_recovery`. A brief
  post-restart transient (short, low peak) is not a spike.
- **Departure + onset.** A trailing (causal) rolling median crossing
  baseline + 0.12 with persistence triggers a model comparison: a step
  model (mean change-point over the smoothed series) versus a rise
  model (flat baseline + rising line). The better fit wins. A thin step
  (e.g. +0.05 log10) that never crosses the departure threshold is
  caught by a mean change-point with a local-jump significance test.
  When the post-onset level plateaus (step shape), the onset is walked
  back to the last reading still at baseline, so a finite ramp's onset
  is when the transition begins, not mid-ramp.
- **Confirmation gate.** A change is confirmed only with 7+ readings
  at/after onset spanning 14+ days, 6+ strictly before spanning 10+
  days, and 15+ active readings spanning 14+ days overall; otherwise
  a detected departure is `insufficient_data` (rules B/C and the
  ambiguous zone).
- **Shape.** End level back near baseline with a real peak is a spike;
  a level still rising in the final portion is `sustained_rise`;
  otherwise a plateau is `step_stable`.

Verified: 8/8 dev examples (label exact, onset within 4 days of the
reference) and 11/12 on a synthetic mini-set covering each label and
the known traps (thin step 0.05, finite ramp vs sustained rise, spike
with recovery, restart transient, floor stretches, interleaved low
levels, Rules A/B/C). The one mini-set miss is an accelerating rise
whose level is invisible for ~10 days after onset. Output is
deterministic — byte-identical across runs — and a single case runs
in ~0.06 s, well under the 1.2 s cap.
