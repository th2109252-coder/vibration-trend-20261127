# Vibration trend classification and onset estimation.
#
# Reads one JSON line {"timestamps": [...], "values": [...]} from each .in
# file in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
# {"label": ..., "onset_time": ...} to the matching .out file in
# MAKEFUN_OUTPUT_DIR (default /output).  Python 3.13 standard library only.
#
# Method (all in log-amplitude space, where level changes are additive):
#   1. Split off low "floor" readings logged during inactive periods.  In
#      log space the floor is a well separated low cluster; a low cluster is
#      accepted as floor only when its time pattern proves it (interleaved
#      with active readings, sandwiched between similar active levels, a
#      short active tail, or a long low prefix at a very large ratio), so a
#      genuine low plateau before a step is never removed.
#   2. Drop isolated glitches and brief restart transients (short deviating
#      runs that revert to the previous level) from the fitting set.  They
#      still count as active readings for the data-sufficiency rules.
#   3. Apply the insufficiency rules A (fewer than 15 active readings) and
#      B (active span under 14 days).
#   4. Detect a change on binned medians with segmented fits (flat/flat for
#      a step, flat/rising for a rise), requiring a clear, persistent level
#      shift; refine the onset on the raw points with prefix sums.
#   5. Classify the post-onset shape: recovery toward the old baseline is a
#      spike, a flattening plateau is a step, continued rise is a rise.
#   6. Enforce the confirmation gates (6 pre-onset readings spanning 10
#      days, 7 post-onset readings spanning 14 days); an unconfirmed
#      departure is no change, except a clear tail-only departure with 2-5
#      elevated readings inside 7 days, which is insufficient data (rule C).
#
# Deterministic: no randomness, no wall-clock, no environment-dependent
# branching (input/output directories are the only environment reads).

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

LOG = math.log


# ---------------------------------------------------------------- utilities

def median(xs):
    """Median of a non-empty list of floats."""
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, centre):
    """Robust sigma (1.4826 * MAD), floored so tiny noise stays usable."""
    if len(xs) < 3:
        return 0.05
    dev = sorted(abs(x - centre) for x in xs)
    n = len(dev)
    m = n // 2
    mad = dev[m] if n % 2 else 0.5 * (dev[m - 1] + dev[m])
    return max(0.02, 1.4826 * mad)


# ------------------------------------------------------- floor / active split

def _clusters(sorted_y, gap):
    """Split sorted log values into clusters at gaps wider than `gap`."""
    groups = [[sorted_y[0]]]
    for v in sorted_y[1:]:
        if v - groups[-1][-1] > gap:
            groups.append([v])
        else:
            groups[-1].append(v)
    return groups


def identify_active(t, y):
    """Return a boolean mask: True for active (machine-on) readings.

    Peels off the lowest log-value cluster while it validates as floor
    readings (see module docstring).  `t` and `y` are time-ordered.
    """
    n = len(t)
    active = [True] * n
    for _ in range(3):
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 4:
            break
        ys = sorted(y[i] for i in idx)
        groups = _clusters(ys, 0.37)
        if len(groups) < 2:
            break
        low = groups[0]
        rest_all = [v for g in groups[1:] for v in g]
        low_med = median(low)
        rest_med = median(rest_all)
        ratio = rest_med - low_med  # log ratio of the low cluster to all higher readings
        if ratio < LOG(2.5):
            break  # too close to be floor; likely an operating level
        # A floor cluster is a minority level: when the low cluster is
        # most of the series AND spans a wide range, it is the series
        # itself (e.g. the low plateau of a steep rise whose top readings
        # split off), not floor.  A flat majority-low cluster (an
        # inactive-heavy series) is still floor.
        if len(low) > 0.6 * len(ys) and (low[-1] - low[0]) > 1.0:
            break
        # Time pattern of the low cluster.
        low_set = set()
        # membership by value: values <= max(low) belong to the low cluster
        # (clusters are contiguous in value, so this is exact).
        cut = low[-1]
        low_idx = [i for i in idx if y[i] <= cut]
        low_times = [t[i] for i in low_idx]
        rest_idx = [i for i in idx if y[i] > cut]
        rest_times = [t[i] for i in rest_idx]
        # Time pattern of the low cluster.  A genuinely interleaved
        # floor level recurs after a sustained stretch (>= 2 readings)
        # of higher values.  A single stray high reading (a glitch)
        # splitting a genuine pre-change plateau in two must not
        # count, and neither must a lone low reading inside the active
        # burst: count high runs of length >= 2 that have low runs on
        # both sides.
        runs = []
        for i in idx:
            cur_low = y[i] <= cut
            if runs and runs[-1][0] == cur_low:
                runs[-1][1] += 1
            else:
                runs.append([cur_low, 1])
        seps = 0
        for k in range(1, len(runs) - 1):
            if (not runs[k][0] and runs[k][1] >= 2
                    and runs[k - 1][0] and runs[k + 1][0]):
                seps += 1
        rest_span = rest_times[-1] - rest_times[0] if len(rest_times) > 1 else 0.0
        is_prefix = low_times[-1] <= rest_times[0]
        is_suffix = low_times[0] >= rest_times[-1]
        sandwiched = (rest_times[0] < low_times[0]
                      and rest_times[-1] > low_times[-1])
        sandwich_ok = False
        if sandwiched:
            before = [y[i] for i in rest_idx if t[i] < low_times[0]]
            after = [y[i] for i in rest_idx if t[i] > low_times[-1]]
            if before and after:
                sandwich_ok = abs(median(before) - median(after)) < LOG(2.0)
        is_floor = False
        if seps >= 1:
            is_floor = True
        elif sandwich_ok:
            is_floor = True
        elif is_prefix and rest_span < 14.0 and ratio > LOG(3.0):
            is_floor = True
        elif is_prefix and ratio > LOG(8.0):
            is_floor = True
        elif is_suffix and ratio > LOG(3.0):
            is_floor = True
        if not is_floor:
            break
        for i in low_idx:
            active[i] = False
    # cleanup: isolated readings far below their time neighbours (a
    # fragmented floor whose values are too spread out to cluster).
    # Neighbours must be near in time, so a genuine level change across
    # a long gap is never mistaken for a dip.
    for _ in range(2):
        idx = [i for i in range(n) if active[i]]
        drop = []
        for pos, i in enumerate(idx):
            neigh = []
            for q in (pos - 2, pos - 1, pos + 1, pos + 2):
                if 0 <= q < len(idx) and abs(t[idx[q]] - t[i]) <= 10.0:
                    neigh.append(y[idx[q]])
            if len(neigh) >= 2 and y[i] < median(neigh) - LOG(2.5):
                drop.append(i)
        if not drop:
            break
        for i in drop:
            active[i] = False
    return active


# ------------------------------------------------- glitch / transient removal

def fit_mask(t, y):
    """Boolean mask of points to use for fitting (active points minus
    isolated glitches and brief reverting transients)."""
    n = len(t)
    keep = [True] * n
    if n < 5:
        return keep
    dev = [0.0] * n
    cand = [False] * n
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        neigh = [y[j] for j in range(lo, hi) if j != i]
        med = median(neigh)
        # robust neighbour spread (MAD sigma): max-min is inflated when
        # the neighbours themselves hold other transient readings
        spread = mad_sigma(neigh, med)
        dev[i] = y[i] - med
        if abs(dev[i]) > 0.35 and spread < 0.45:
            cand[i] = True
    # Group consecutive candidates into runs.
    i = 0
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and cand[j + 1]:
            j += 1
        run = list(range(i, j + 1))
        drop = False
        if len(run) == 1:
            drop = True  # isolated glitch
        elif len(run) <= 6:
            # A brief run is a transient only if the series reverts to the
            # level it had just before the run, and only if it is brief
            # in time: a genuine spike is multi-day, so a reverting run
            # spanning more than a couple of days is kept.
            before = [y[k] for k in range(max(0, i - 3), i)]
            after = [y[k] for k in range(j + 1, min(n, j + 4))]
            if before and after:
                dur = t[j] - t[i]
                if (abs(median(after) - median(before)) < 0.35
                        and dur <= 2.5):
                    drop = True
        if drop:
            for k in run:
                keep[k] = False
        i = j + 1
    return keep


# ------------------------------------------------------------ change detection

def _bin_series(t, y):
    """Equal-time bins; returns (bin_time, bin_value, bin_count, edges)."""
    span = t[-1] - t[0]
    nb = int(span / 2.0)
    if nb < 12:
        nb = 12
    if nb > 60:
        nb = 60
    width = span / nb
    buckets = [[] for _ in range(nb)]
    times = [[] for _ in range(nb)]
    for ti, yi in zip(t, y):
        k = int((ti - t[0]) / width)
        if k >= nb:
            k = nb - 1
        buckets[k].append(yi)
        times[k].append(ti)
    bt, bv, bc = [], [], []
    for k in range(nb):
        if buckets[k]:
            bt.append(median(times[k]))
            bv.append(median(buckets[k]))
            bc.append(len(buckets[k]))
    return bt, bv, bc, width


def _wmedian(vals, weights):
    """Weighted median of values (parallel lists)."""
    pairs = sorted(zip(vals, weights))
    total = sum(weights)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= 0.5 * total:
            return v
    return pairs[-1][0]


def _wline(ts, vals, weights, t_ref):
    """Weighted least-squares line of values on time; returns
    (slope, value at t_ref).  Falls back to the weighted mean."""
    sw = sum(weights)
    if sw <= 0:
        return 0.0, 0.0
    mt = sum(w * (t - t_ref) for t, w in zip(ts, weights)) / sw
    mv = sum(w * v for v, w in zip(vals, weights)) / sw
    den = sum(w * (t - t_ref - mt) ** 2 for t, w in zip(ts, weights))
    if den <= 1e-12:
        return 0.0, mv
    num = sum(w * (t - t_ref - mt) * (v - mv)
              for t, v, w in zip(ts, vals, weights))
    slope = num / den
    return slope, mv - slope * mt


def detect_change(bt, bv, bc, ft, fy):
    """Search binned medians for a change point.

    Models are fit in value space (a rise is linear in amplitude, a step
    is two plateaus) but scored in log space, where the noise is
    homoscedastic: log scoring makes an early split pay for the flat
    readings a rising line would over-predict, which localises a rise's
    onset sharply.  Returns (model, edge, shift, sigma, pre_level,
    post_model) or None; post_model is ("const", level) or
    ("line", slope, value_at_ref, t_ref) in value space.
    """
    nb = len(bt)
    if nb < 4:
        return None
    w = [float(c) for c in bc]
    bv_log = [LOG(max(v, 1e-12)) for v in bv]
    t_ref = bt[nb // 2]
    null_lev = _wmedian(bv, w)
    sse0 = sum(wi * (li - LOG(max(null_lev, 1e-12))) ** 2
               for wi, li in zip(w, bv_log))
    if sse0 <= 1e-12:
        return None
    # gate counts on the raw fit points, per bin edge
    edges = []
    for s in range(1, nb):
        edge = bt[s - 1] + (bt[s] - bt[s - 1]) * 0.5
        npre = sum(1 for x in ft if x < edge)
        npost = len(ft) - npre
        pre_t = [x for x in ft if x < edge]
        post_t = [x for x in ft if x >= edge]
        if npre < 6 or npost < 7:
            continue
        if pre_t[-1] - pre_t[0] < 10.0 or post_t[-1] - post_t[0] < 14.0:
            continue
        edges.append((s, edge))
    best = None  # (bic, model, edge, shift, sigma, pre_lev, post_model)
    for s, edge in edges:
        pre_lev = _wmedian(bv[:s], w[:s])
        post_lev = _wmedian(bv[s:], w[s:])
        if pre_lev <= 0 or post_lev <= 0:
            continue
        shift = LOG(post_lev) - LOG(pre_lev)
        if shift <= 0:
            continue  # only upward changes are labelled changes
        lp = LOG(pre_lev)
        sse_step = sum(wi * (li - lp) ** 2
                       for wi, li in zip(w[:s], bv_log[:s]))
        sse_step += sum(wi * (li - LOG(post_lev)) ** 2
                        for wi, li in zip(w[s:], bv_log[s:]))
        slope, vat = _wline(bt[s:], bv[s:], w[s:], t_ref)
        floor = 0.05 * pre_lev
        sse_rise = sum(wi * (li - lp) ** 2
                       for wi, li in zip(w[:s], bv_log[:s]))
        for wi, ti, li in zip(w[s:], bt[s:], bv_log[s:]):
            mv = slope * (ti - t_ref) + vat
            if mv < floor:
                mv = floor
            sse_rise += wi * (li - LOG(mv)) ** 2
        for model, sse, p in (("step", sse_step, 3),
                              ("rise", sse_rise, 4)):
            improve = (sse0 - sse) / sse0
            if improve < 0.25 or shift < 0.10:
                continue
            sig = math.sqrt(max(sse, 1e-12) / max(nb - 4, 1))
            se = sig * math.sqrt(1.0 / max(s, 1) + 1.0 / max(nb - s, 1))
            if shift < 3.0 * se:
                continue
            bic = nb * LOG(max(sse, 1e-12) / nb) + p * LOG(nb)
            post_model = ("const", post_lev) if model == "step" else \
                ("line", slope, vat, t_ref)
            if best is None or bic < best[0]:
                best = (bic, model, edge, shift, sig, pre_lev, post_model)
    if best is None:
        return None
    _, model, edge, shift, sigma, pre_lev, post_model = best
    return (model, edge, shift, sigma, pre_lev, post_model)


def detect_spike(bt, bv, bc, ft, fy):
    """Backstop for spikes the step/rise fits miss: a spike's post
    segment is a mix of elevation and recovery, so neither a plateau
    nor a line fits it well and its level shift looks small.  Look
    instead for a post segment whose rolling peak towers over the
    pre level while its tail has recovered most of the way back.
    Returns (edge, pre_level) or None."""
    nb = len(bt)
    if nb < 6:
        return None
    w = [float(c) for c in bc]
    best = None
    for s in range(1, nb):
        edge = bt[s - 1] + (bt[s] - bt[s - 1]) * 0.5
        pre_t = [x for x in ft if x < edge]
        post_t = [x for x in ft if x >= edge]
        if len(pre_t) < 6 or len(post_t) < 7:
            continue
        if pre_t[-1] - pre_t[0] < 10.0 or post_t[-1] - post_t[0] < 14.0:
            continue
        pre_lev = _wmedian(bv[:s], w[:s])
        if pre_lev <= 0:
            continue
        post = bv[s:]
        if len(post) < 3:
            continue
        peak = max(median(post[i:i + 3]) for i in range(len(post) - 2))
        late = median(post[-3:])
        elev = LOG(peak) - LOG(pre_lev)
        elev_late = LOG(late) - LOG(pre_lev)
        if elev > 0.5 and elev_late < 0.45 * elev \
                and LOG(peak) - LOG(late) > 0.25:
            # Take the LATEST edge achieving near-max elevation: the
            # earliest such edge sits far before the spike (its post
            # segment merely still contains the peak), which drags the
            # onset scan window early and fires on cycle highs.
            if best is None or elev > best[0] + 0.05:
                best = (elev, edge, pre_lev)
            elif elev >= best[0] - 0.05 and edge > best[1]:
                best = (elev, edge, pre_lev)
    if best is None:
        return None
    return (best[1], best[2])


def estimate_onset(ft, fy, edge, pre_lev):
    """First sustained departure from the detected pre-change level.

    The onset is the midpoint between the last reading before, and the
    first reading of, the first run whose 3-point rolling median sits
    0.165 log units above the pre level and stays above it.  The level
    (not a fitted line) is what makes this work for gradual rises, whose
    kink a segmented fit localises poorly.  Returns None when no such
    departure exists near the detected edge.
    """
    n = len(ft)
    if n < 8 or pre_lev <= 0:
        return None
    base = LOG(pre_lev)
    lo = edge - 30.0
    hi = edge + 30.0
    for j in range(1, n - 1):
        if ft[j] < lo:
            continue
        if ft[j] > hi:
            break
        m1 = median(fy[j - 1:j + 2])
        if m1 <= base + 0.165:
            continue
        nxt = fy[j + 1:j + 4]
        if nxt and median(nxt) <= base + 0.10:
            continue
        tail = fy[j:j + 5]
        if median(tail) <= base + 0.10:
            continue
        return 0.5 * (ft[j - 1] + ft[j])
    return None


def refine_onset(ft, fy, model, edge, pre_lev, post_model, width=15.0):
    """Scan raw splits near `edge`, scoring each against the frozen
    detection model in log space.  The model (pre plateau, post plateau
    or post line in value space) is fit once on the bins; per-point
    log-residual squares and their prefix sums then make every split
    O(1).  The onset is the midpoint between the readings straddling
    the best split.  Returns None when no split in the window qualifies.
    """
    n = len(ft)
    if n < 14:
        return None
    lp = LOG(max(pre_lev, 1e-12))
    floor = 0.05 * pre_lev
    pp_pre = [0.0] * (n + 1)
    pp_post = [0.0] * (n + 1)
    for i in range(n):
        r = (fy[i] - lp) ** 2
        pp_pre[i + 1] = pp_pre[i] + r
        if post_model[0] == "const":
            mp = LOG(max(post_model[1], 1e-12))
        else:
            _, slope, vat, t_ref = post_model
            mv = slope * (ft[i] - t_ref) + vat
            if mv < floor:
                mv = floor
            mp = LOG(max(mv, 1e-12))
        r = (fy[i] - mp) ** 2
        pp_post[i + 1] = pp_post[i] + r
    best = None
    for k in range(1, n):
        if not (edge - width <= ft[k] <= edge + width):
            continue
        if k < 6 or n - k < 7:
            continue
        if ft[k - 1] - ft[0] < 10.0 or ft[-1] - ft[k] < 14.0:
            continue
        sse = pp_pre[k] + (pp_post[n] - pp_post[k])
        if best is None or sse < best[0]:
            best = (sse, k)
    if best is None:
        return None
    k = best[1]
    return 0.5 * (ft[k - 1] + ft[k])


# ------------------------------------------------------------- shape classify

def classify_shape(ft, fy, onset):
    """Classify the post-onset shape: spike / step / rise."""
    pre = [y for t, y in zip(ft, fy) if t < onset]
    post = [(t, y) for t, y in zip(ft, fy) if t >= onset]
    if len(pre) < 6 or len(post) < 7:
        return "no_change"
    pre_level = median(pre)
    # tertiles by point count (time thirds go empty across long gaps)
    m = len(post)
    e_lev = median([y for _, y in post[:m // 3]]) if m // 3 else post[0][1]
    mid = post[m // 3:2 * m // 3] or post[m // 3:]
    late = post[2 * m // 3:] or post[-1:]
    m_lev = median([y for _, y in mid])
    l_lev = median([y for _, y in late])
    # rolling-median peak over the post segment; the window is capped
    # so the scan stays linear on very dense series (a 30000-reading
    # case must finish in well under 1.2 s)
    w = min(max(3, len(post) // 10), 15)
    peak = max(median([y for _, y in post[i:i + w]])
               for i in range(0, len(post) - w + 1))
    elev_peak = peak - pre_level
    elev_late = l_lev - pre_level
    # spike: a clear elevation that mostly recovers by the end, with
    # enough elevated readings over enough days to be genuine (a brief
    # restart transient is not a spike)
    if elev_peak > 0.25 and elev_late < 0.45 * elev_peak \
            and peak - l_lev > 0.25:
        hi = [(tt, yy) for tt, yy in post
              if yy > pre_level + 0.5 * elev_peak]
        if len(hi) >= 6 and hi[-1][0] - hi[0][0] >= 2.0:
            return "spike_recovery"
    # step vs rise: is the level still climbing in the second half?
    t0 = post[0][0]
    t1 = post[-1][0]
    span = t1 - t0
    if span <= 0:
        return "step_stable"
    second = [(t, y) for t, y in post if t >= t0 + span * 0.5]
    # residual noise around the trend (first differences), not the raw
    # spread of the post values, which the trend itself inflates
    diffs = [post[i + 1][1] - post[i][1] for i in range(len(post) - 1)
             if post[i + 1][0] - post[i][0] <= 3.0]
    if len(diffs) >= 4:
        sigma = max(0.02, mad_sigma(diffs, median(diffs)) / math.sqrt(2.0))
    else:
        sigma = mad_sigma([y for _, y in post],
                          median([y for _, y in post]))
    rise = False
    if len(second) >= 4:
        st = [t for t, _ in second]
        sy = [y for _, y in second]
        mt, my = median(st), median(sy)
        num = sum((a - mt) * (b - my) for a, b in zip(st, sy))
        den = sum((a - mt) ** 2 for a in st)
        if den > 1e-9:
            slope = num / den
            rise_amt = slope * (st[-1] - st[0])
            se = sigma / math.sqrt(len(second))
            if rise_amt > max(0.12, 3.0 * se):
                rise = True
    dlm = l_lev - m_lev
    se_lm = sigma * math.sqrt(1.0 / len(mid) + 1.0 / len(late))
    if dlm > max(0.12, 3.0 * se_lm):
        rise = True
    return "sustained_rise" if rise else "step_stable"


# ------------------------------------------------------------------ rule C

def rule_c_tail(at, ay, ft, fy, sigma):
    """Tail-only departure -> insufficient_data?  `at`/`ay` are the active
    (floor removed, glitches kept) log series; `ft`/`fy` the fit series.
    Returns True when rule C applies."""
    n = len(ft)
    if n < 8:
        return False
    base_all = median(fy)
    # candidate tail starts: post-onset fit count in 2..5
    for k in range(n - 5, n - 1):
        post = fy[k:]
        if len(post) < 2 or len(post) > 5:
            continue
        pre = fy[:k]
        if len(pre) < 6:
            continue
        if ft[k - 1] - ft[0] < 10.0:
            continue
        # baseline from the pre readings shortly before the tail
        near = [y for t, y in zip(ft, fy) if ft[k] - 40.0 <= t < ft[k]]
        base = median(near) if len(near) >= 6 else median(pre)
        # "only at the very end": the readings just before the tail
        # must still sit at the early baseline.  A rise or step that
        # began earlier also ends elevated, but is not rule C.
        early = pre[:max(6, len(pre) // 2)]
        base_early = median(early)
        near_pre = pre[-8:] if len(pre) >= 8 else pre
        if median(near_pre) > base_early + 0.12:
            continue
        sig_pre = mad_sigma(pre, median(pre))
        tail_level = median(post)
        elev = tail_level - base
        if elev < max(0.15, 4.0 * sig_pre):
            continue
        # tail must stay elevated to the very end, not decay away
        if median(post[-2:]) < base + 0.5 * elev:
            continue
        # not a decay: last half not clearly below first half
        if len(post) >= 4 and median(post[len(post) // 2:]) < median(post[:2]) - 0.10:
            continue
        # not a return to an earlier high regime: no earlier sustained
        # window sits at the tail level
        returned = False
        for i in range(0, len(pre) - 9):
            win = pre[i:i + 10]
            if ft[i + 9] - ft[i] >= 10.0 and abs(median(win) - tail_level) < 0.15:
                returned = True
                break
        if returned:
            continue
        # time condition on the full active timestamps (glitches kept)
        last_active = at[-1]
        first_tail_t = ft[k]
        prev = [x for x in at if x < first_tail_t]
        if not prev:
            continue
        last_pre_t = prev[-1]
        midpoint = 0.5 * (last_pre_t + first_tail_t)
        if last_active - midpoint < 7.0:
            return True
    return False


# ---------------------------------------------------------------------- solve

def solve(timestamps, values):
    t = list(timestamps)
    v = [max(float(x), 1e-12) for x in values]
    y = [LOG(x) for x in v]
    n = len(t)
    if n == 0:
        return ("insufficient_data", None)
    active = identify_active(t, y)
    at = [t[i] for i in range(n) if active[i]]
    ay = [y[i] for i in range(n) if active[i]]
    # rules A and B on the active readings (glitches count)
    if len(at) < 15:
        return ("insufficient_data", None)
    if at[-1] - at[0] < 14.0:
        return ("insufficient_data", None)
    keep = fit_mask(at, ay)
    ft = [at[i] for i in range(len(at)) if keep[i]]
    fy = [ay[i] for i in range(len(at)) if keep[i]]
    if len(ft) < 15 or ft[-1] - ft[0] < 14.0:
        # fitting set too thin (e.g. most readings were glitches): fall back
        # to the active set itself
        ft, fy = at, ay
    # detection bins are built from amplitudes (value space); all other
    # stages work in log space
    fv = [math.exp(v) for v in fy]
    bt, bv, bc, width = _bin_series(ft, fv)
    found = detect_change(bt, bv, bc, ft, fy)
    spike = None
    if found is None:
        spike = detect_spike(bt, bv, bc, ft, fy)
        if spike is None:
            if rule_c_tail(at, ay, ft, fy, 0.05):
                return ("insufficient_data", None)
            return ("no_change", None)
        edge, pre_lev = spike
        model, post_model, sigma = "spike", None, 0.05
        onset = estimate_onset(ft, fy, edge, pre_lev)
        if onset is None:
            onset = edge
    else:
        model, edge, shift, sigma, pre_lev, post_model = found
        onset = estimate_onset(ft, fy, edge, pre_lev)
        if onset is None:
            onset = refine_onset(ft, fy, model, edge, pre_lev, post_model)
        if onset is None:
            onset = edge
    onset = min(max(onset, t[0]), t[-1])
    # confirmation gates on the active readings (glitches count)
    pre_a = [x for x in at if x < onset]
    post_a = [x for x in at if x >= onset]
    if len(pre_a) < 6 or len(post_a) < 7:
        if rule_c_tail(at, ay, ft, fy, sigma):
            return ("insufficient_data", None)
        return ("no_change", None)
    if pre_a[-1] - pre_a[0] < 10.0 or post_a[-1] - post_a[0] < 14.0:
        if rule_c_tail(at, ay, ft, fy, sigma):
            return ("insufficient_data", None)
        return ("no_change", None)
    label = classify_shape(ft, fy, onset)
    if label == "no_change":
        if rule_c_tail(at, ay, ft, fy, sigma):
            return ("insufficient_data", None)
        return ("no_change", None)
    onset = min(max(onset, t[0]), t[-1])
    return (label, round(onset, 4))


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    ins = [nm for nm in names if nm.endswith(".in")]
    if not ins:
        # single-file fallback: the input dir itself may be a file path
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    for nm in ins:
        stem = nm[:-3]
        with open(os.path.join(in_dir, nm), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = solve(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
