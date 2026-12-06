#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Stdlib-only classifier. Reads a UTF-8 JSON line {"timestamps": [...],
"values": [...]} from a .in file in MAKEFUN_INPUT_DIR (default /input) and
writes {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).  If stems are given on the command
line, only those are processed; otherwise every .in file in the input dir.

Method (log10 amplitude space; all genuine changes are upward):
  1. Flag isolated glitches (single readings far from their neighbours).
  2. Flag low "floor" readings: a reading is floor iff readings at least
     0.5 log10 higher exist BOTH before and after it.  A low level that
     opens the series (no higher reading before it) is the baseline, not
     floor; a low level that returns to a higher level is floor/inactive.
  3. Rule A/B gate on active readings (floor excluded, glitches kept as
     timestamps): <15 active readings or span <14 days -> insufficient_data.
  4. Baseline L0 = 75th percentile of active readings in the first
     10 days (extended to 20 days if fewer than 6 readings).  The upper
     percentile resists leading low readings (recurring low levels).
  5. Spike scan: a run of >=4 active readings above L0+0.15 spanning
     >=2 days, peak >= L0+0.20, whose following readings recover to
     within 0.15 of L0 -> spike_recovery (onset = first elevated reading).
     A brief post-restart transient (short, low peak) is not a spike.
  6. Departure scan on a trailing (causal) rolling median: first
     crossing of L0+0.12 that persists.  Onset by model comparison:
     a step model (median change-point over the smoothed series) versus
     a rise model (flat baseline + rising line); the better fit wins.
     Thin-step fallback: compare medians of the first/last quarters;
     if the shift is >=0.05 and significant, locate the change point.
  7. Confirmation gate (from the brief): a change is confirmed only if
     >=7 readings at/after onset spanning >=14 days, >=6 strictly before
     onset spanning >=10 days, >=15 active overall spanning >=14 days.
     Otherwise a detected departure is insufficient_data (rules B/C and
     the ambiguous zone).
  8. Shape: end level back near L0 with a real peak -> spike_recovery
     (already handled); level still rising in the final portion ->
     sustained_rise; otherwise a plateau -> step_stable.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    if n % 2:
        return xs[n // 2]
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def percentile(xs, p):
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * p
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def classify(t, v):
    n = len(t)
    if n == 0:
        return {"label": "insufficient_data", "onset_time": None}
    y = [math.log10(x) if x > 0 else -12.0 for x in v]

    # ---- 1. glitch flags: isolated single-point deviations ----------
    glitch = [False] * n
    for i in range(n):
        nb = [y[j] for j in range(max(0, i - 2), min(n, i + 3)) if j != i]
        if len(nb) < 2:
            continue
        m = median(nb)
        spread = max(nb) - min(nb)
        if abs(y[i] - m) > 0.55 and spread < 0.35:
            glitch[i] = True

    # ---- 2. floor flags: higher readings (>= +0.5) on BOTH sides ----
    pref = [0.0] * n
    run = -1e18
    for i in range(n):
        pref[i] = run
        if y[i] > run:
            run = y[i]
    suff = [0.0] * n
    run = -1e18
    for i in range(n - 1, -1, -1):
        suff[i] = run
        if y[i] > run:
            run = y[i]
    floor = [False] * n
    for i in range(n):
        if pref[i] >= y[i] + 0.5 and suff[i] >= y[i] + 0.5:
            floor[i] = True
    # Leading floor: a low level that opens the series has no higher
    # reading before it, but it is still floor if the same low level
    # recurs later with higher readings on both sides.  Flag leading
    # readings at the floor level (within 0.15) before the first
    # reading clearly above the floor level.
    flagged = [y[i] for i in range(n) if floor[i]]
    if len(flagged) >= 3:
        lf = median(flagged)
        first_hi = None
        for i in range(n):
            if y[i] > lf + 0.5:
                first_hi = i
                break
        if first_hi is not None:
            for i in range(first_hi):
                if not floor[i] and abs(y[i] - lf) <= 0.15:
                    floor[i] = True

    # active readings: not floor.  Glitches stay active for counts/spans.
    act = [i for i in range(n) if not floor[i]]
    if len(act) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    t0 = t[act[0]]
    t1 = t[act[-1]]
    if t1 - t0 < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    # level series for statistics: active, non-glitch readings
    li = [i for i in act if not glitch[i]]
    if len(li) < 8:
        li = list(act)
    lt = [t[i] for i in li]
    ly = [y[i] for i in li]
    m = len(ly)

    # ---- 4. baseline L0 ----------------------------------------------
    early = [ly[k] for k in range(m) if lt[k] <= lt[0] + 10.0]
    if len(early) < 6:
        early = [ly[k] for k in range(m) if lt[k] <= lt[0] + 20.0]
    if len(early) < 6:
        early = ly[:8]
    L0 = percentile(early, 0.75)

    # trailing (causal) rolling median, window 7
    s = []
    for i in range(m):
        s.append(median(ly[max(0, i - 6):i + 1]))

    # ---- 5. spike scan ----------------------------------------------
    spike_idx = None
    i = 0
    while i < m:
        if ly[i] > L0 + 0.15:
            j = i
            while j + 1 < m and ly[j + 1] > L0 + 0.15:
                j += 1
            run_n = j - i + 1
            run_span = lt[j] - lt[i]
            peak = max(ly[i:j + 1])
            rec = ly[j + 1:j + 11]
            rec_ok = len(rec) >= 5 and abs(median(rec) - L0) <= 0.15
            if (run_n >= 4 and run_span >= 2.0 and peak >= L0 + 0.20
                    and rec_ok):
                spike_idx = i
                break
            i = j + 1
        else:
            i += 1

    dep_idx = None
    dep_kind = None
    onset = None

    if spike_idx is not None:
        dep_idx = spike_idx
        dep_kind = "spike"
        if dep_idx > 0:
            onset = 0.5 * (lt[dep_idx - 1] + lt[dep_idx])
        else:
            onset = lt[dep_idx]
    else:
        # ---- 6a. departure scan on the trailing smoothed level ------
        cand = None
        for i in range(m):
            if s[i] > L0 + 0.12:
                nxt = s[i:min(m, i + 5)]
                if median(nxt) > L0 + 0.10:
                    cand = i
                    break
        if cand is not None:
            dep_idx = cand
            onset, dep_kind = _onset_by_models(lt, ly, s, L0, cand)
            if onset is None:
                onset = (0.5 * (lt[cand - 1] + lt[cand]) if cand > 0
                         else lt[cand])
                dep_kind = "rise"
            # If the post-onset level PLATEAUS (step shape), the onset
            # from a model fit can land mid-transition (a finite ramp,
            # or the midpoint of a sparse gap).  Walk back to the last
            # reading still at baseline: the onset is when the
            # transition begins.  A genuine rise keeps rising
            # (L_end >> L_mid) and is left alone.
            post_span = t1 - onset
            tail = [ly[k] for k in range(m)
                    if lt[k] >= t1 - max(5.0, 0.15 * post_span)]
            L_end = median(tail) if tail else ly[-1]
            mid_lo = onset + 0.60 * post_span
            mid_hi = onset + 0.75 * post_span
            mid = [ly[k] for k in range(m)
                   if mid_lo <= lt[k] <= mid_hi]
            L_mid = median(mid) if mid else L_end
            if L_end - L_mid <= 0.10:
                onset = _walk_back_to_baseline(lt, ly, L0, onset)
        else:
            # ---- 6b. thin-step fallback ------------------------------
            # A thin step (e.g. +0.05) never crosses the L0+0.12
            # departure threshold.  Detect it with a mean change-point
            # (sharp peak even for thin steps) plus a significance test.
            bk = _mean_changepoint(ly, s)
            if bk is not None:
                med_shift = abs(median(ly[bk:]) - median(ly[:bk]))
                mean_diff = abs(sum(ly[bk:]) / (m - bk)
                                - sum(ly[:bk]) / bk)
                mad = median([abs(v - median(ly)) for v in ly]) or 0.05
                sig = 1.4826 * mad
                se = sig * math.sqrt(1.0 / bk + 1.0 / (m - bk))
                # A step is a LOCAL discontinuity: the 5 readings just
                # before vs just after the split must jump.  A slow
                # drift (dev-2: +0.03 over the series) has a large
                # global shift but no local jump, and must stay no_change.
                local_jump = abs(median(ly[bk:min(m, bk + 5)])
                                 - median(ly[max(0, bk - 5):bk]))
                if (med_shift >= 0.035 and mean_diff >= 0.03
                        and mean_diff > 3.0 * se
                        and local_jump >= 0.035):
                    dep_idx = bk
                    dep_kind = "step"
                    onset = 0.5 * (lt[bk - 1] + lt[bk])
            if dep_idx is None:
                return {"label": "no_change", "onset_time": None}

    # ---- 7. confirmation gate ---------------------------------------
    pre_all = [i for i in act if t[i] < onset - 1e-9]
    post_all = [i for i in act if t[i] >= onset - 1e-9]
    if (len(post_all) < 7 or len(pre_all) < 6
            or (t1 - onset) < 14.0
            or (pre_all and (t[pre_all[-1]] - t[pre_all[0]]) < 10.0)
            or (post_all and (t[post_all[-1]] - t[post_all[0]]) < 14.0)):
        return {"label": "insufficient_data", "onset_time": None}
    pre_idx = [k for k in range(m) if lt[k] < onset - 1e-9]
    post_idx = [k for k in range(m) if lt[k] >= onset - 1e-9]
    if len(post_idx) < 7 or len(pre_idx) < 6:
        return {"label": "insufficient_data", "onset_time": None}

    # ---- 8. shape ----------------------------------------------------
    if dep_kind == "spike":
        return {"label": "spike_recovery", "onset_time": round(onset, 4)}

    post_span = t1 - onset
    tail = [ly[k] for k in range(m)
            if lt[k] >= t1 - max(5.0, 0.15 * post_span)]
    L_end = median(tail) if tail else ly[-1]
    mid_lo = onset + 0.60 * post_span
    mid_hi = onset + 0.75 * post_span
    mid = [ly[k] for k in range(m) if mid_lo <= lt[k] <= mid_hi]
    L_mid = median(mid) if mid else L_end
    peak = max(s)

    if L_end - L0 <= 0.15 and peak - L0 >= 0.20:
        return {"label": "spike_recovery", "onset_time": round(onset, 4)}
    if L_end - L_mid > 0.10:
        return {"label": "sustained_rise", "onset_time": round(onset, 4)}
    return {"label": "step_stable", "onset_time": round(onset, 4)}


def _mean_changepoint(ly, s):
    """Best split by mean difference (sharp peak for thin steps).

    Coarse scan on the smoothed series (robust to transients), then a
    mean-score refine on the raw level series.  Medians are too flat
    for a thin step: many splits give the same median difference.
    """
    m = len(ly)
    if m < 12:
        return None

    def score(arr, k):
        pre = sum(arr[:k]) / k
        post = sum(arr[k:]) / (len(arr) - k)
        return abs(post - pre) * min(k, len(arr) - k) ** 0.5

    step = max(1, m // 200)
    best_k, best_sc = None, -1.0
    for k in range(6, m - 5, step):
        sc = score(s, k)
        if sc > best_sc:
            best_sc, best_k = sc, k
    if best_k is None:
        return None
    # Refine on the raw level series with a wider window: the smoothed
    # series lags a step by ~3 readings, so refine +/-8 to recover the
    # true split.
    for k in range(max(6, best_k - 8), min(m - 5, best_k + 9)):
        sc = score(ly, k)
        if sc > best_sc:
            best_sc, best_k = sc, k
    return best_k


def _walk_back_to_baseline(lt, ly, L0, onset, max_days=15.0):
    """Walk back from `onset` to the last reading still at baseline.

    Uses a time-windowed median (readings within 2 days) so a single
    noisy reading does not stop the walk, and so a median never spans
    a sampling gap (a gap would otherwise let a ramp reading inflate
    the median of a baseline reading across the gap).  Never walks
    back more than max_days.
    """
    m = len(ly)
    cidx = min(range(m), key=lambda k: abs(lt[k] - onset))

    def win_med(j):
        vals = [ly[k] for k in range(max(0, j - 2), min(m, j + 3))
                if abs(lt[k] - lt[j]) <= 2.0]
        return median(vals) if vals else ly[j]

    j = cidx
    while j > 0 and lt[cidx] - lt[j] <= max_days:
        if win_med(j) > L0 + 0.03:
            j -= 1
        else:
            break
    if j < cidx:
        return lt[min(m - 1, j + 1)]
    return onset


def _onset_by_models(lt, ly, s, L0, cand):
    """Pick onset by comparing a step model and a rise model.

    Step model: median change-point over the smoothed series (mean scan
    on s, median refine).  Rise model: flat baseline + rising line,
    scanned around the crossing.  Returns (onset, model) where model is
    "step" or "rise".
    """
    m = len(ly)
    # --- step model: mean scan on the smoothed series ----------------
    tot = sum(s)
    best_k, best_sc = None, -1.0
    pre = 0.0
    for k in range(6, m - 5):
        pre += s[k - 1]
        post = tot - pre
        sc = abs(post / (m - k) - pre / k) * min(k, m - k) ** 0.5
        if sc > best_sc:
            best_sc, best_k = sc, k
    step_k, step_shift = None, 0.0
    if best_k is not None:
        bk, bd = best_k, -1.0
        for k in range(max(6, best_k - 8), min(m - 5, best_k + 9)):
            pre = sum(ly[:k]) / k
            post = sum(ly[k:]) / (m - k)
            sc = abs(post - pre) * min(k, m - k) ** 0.5
            if sc > bd:
                bd, bk = sc, k
        step_k = bk
        step_shift = abs(median(ly[bk:]) - median(ly[:bk]))
        # SSE of the step model on a window around the split
        lo = max(0, bk - 15)
        hi = min(m, bk + 25)
        pre_m = median(ly[lo:bk]) if bk > lo else L0
        post_m = median(ly[bk:hi]) if bk < hi else L0
        sse_step = (sum((v - pre_m) ** 2 for v in ly[lo:bk])
                    + sum((v - post_m) ** 2 for v in ly[bk:hi]))
        n_step = max(1, hi - lo)
    else:
        sse_step, n_step = float("inf"), 1

    # --- rise model: flat + line, scanned around the crossing -------
    best_c, best_sse = None, float("inf")
    for c in range(max(6, cand - 12), min(m - 5, cand + 7)):
        lo = max(0, c - 12)
        hi = min(m, c + 20)
        pre = ly[lo:c]
        post = ly[c:hi]
        if len(pre) < 4 or len(post) < 4:
            continue
        pm = median(pre)
        xs = lt[c:hi]
        ys = post
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 0:
            continue
        slope = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys)) / sxx
        if slope < 0:
            continue
        sse = (sum((v - pm) ** 2 for v in pre)
               + sum((yy - (my + slope * (x - mx))) ** 2
                     for x, yy in zip(xs, ys)))
        if sse < best_sse:
            best_sse, best_c = sse, (c, pm, slope, mx, my)
    if best_c is None:
        return None, "rise"
    c, pm, slope, mx, my = best_c
    n_rise = max(1, min(m, c + 20) - max(0, c - 12))
    # per-point SSE, with a small penalty for the extra slope parameter
    if step_k is not None and step_shift >= 0.25:
        if sse_step / n_step <= 1.15 * (best_sse / n_rise):
            # step model wins: onset at the split
            return 0.5 * (lt[step_k - 1] + lt[step_k]), "step"
    # rise model wins: onset = where the fitted line crosses the baseline
    if slope > 1e-9:
        cross = mx + (pm - my) / slope
        lo_t = lt[max(0, c - 10)]
        hi_t = lt[min(m - 1, c + 5)]
        if lo_t <= cross <= hi_t:
            return cross, "rise"
    return lt[c], "rise"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    stems = sys.argv[1:]
    if not stems:
        stems = sorted(fn[:-3] for fn in os.listdir(in_dir)
                       if fn.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for stem in stems:
        with open(os.path.join(in_dir, stem + ".in"),
                  encoding="utf-8") as fh:
            case = json.load(fh)
        res = classify(case["timestamps"], case["values"])
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
