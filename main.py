"""Vibration trend classification and onset estimation.

For every .in file in MAKEFUN_INPUT_DIR (a UTF-8 JSON line holding the
equal-length arrays "timestamps" and "values"), classify the series and
write the matching .out file in MAKEFUN_OUTPUT_DIR as one JSON line with
exactly the keys "label" and "onset_time".

Labels: sustained_rise, step_stable, spike_recovery, no_change and
insufficient_data.  Python standard library only, fully deterministic:
no clock, no randomness, same input -> same bytes.

Method, in brief: drop the low floor readings logged while the machine is
inactive, set isolated glitches aside (they still count as active
timestamps), then work in log space where level shifts are ratios.  A
recovery-checked scan looks for a spike first (a step's overshoot must not
be mistaken for one, and a duty-cycle shift must not be mistaken for a
step), then a split scan looks for a persistent level shift, refined to an
onset by walking back to where the smoothed series leaves the old level.
Any detected change must pass the brief's confirmation counts before it
is named; an unconfirmable late departure is insufficient_data.
"""

import json
import math
import os
from bisect import bisect_right

LOG = math.log
CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


def med(xs):
    """Median of a non-empty sequence."""
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quant(xs, q):
    """Quantile q of a non-empty sequence, linear interpolation."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    i = q * (len(s) - 1)
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def iqr_sigma(xs):
    """Robust per-point sigma of a log-space segment from its IQR."""
    return (quant(xs, 0.75) - quant(xs, 0.25)) / 1.349


def find_floor(values):
    """Indices of the low inactive (floor) readings, or an empty set.

    The floor is a cluster far below the series' high level: readings
    under 18% of the top-quartile level whose own median sits under 10%
    of that level.  The median guard keeps a genuine low operating
    regime of a rising series from being thrown away.
    """
    n = len(values)
    if n < 4:
        return set()
    s = sorted(values)
    top = s[(3 * n) // 4:]
    high = med(top)
    if high <= 0:
        return set()
    cand = [i for i, v in enumerate(values) if v < 0.18 * high]
    if len(cand) < 2:
        return set()
    if med([values[i] for i in cand]) < 0.10 * high:
        return set(cand)
    return set()


def mark_glitches(av):
    """Indices into av of isolated one-reading glitches.

    A glitch deviates from both active neighbours by more than 3.5x.
    Glitches stay in the active list (their timestamps still count);
    they are only excluded from level estimation.
    """
    out = set()
    for i in range(1, len(av) - 1):
        v = av[i][1]
        a = av[i - 1][1]
        b = av[i + 1][1]
        if v > 3.5 * max(a, b) or v < min(a, b) / 3.5:
            out.add(i)
    return out


def confirmed(active, onset_time, is_spike, spike_end_time):
    """The brief's confirmation counts, in active readings.

    At least 6 active readings strictly before onset spanning at least
    10 days, and at least 7 at or after onset spanning at least 14 days.
    A spike must also show its recovery inside the post-onset group.
    """
    pre = [t for t, _ in active if t < onset_time]
    post = [t for t, _ in active if t >= onset_time]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0:
        return False
    if post[-1] - post[0] < 14.0:
        return False
    if is_spike:
        after = [t for t, _ in active if t > spike_end_time]
        if not after:
            return False
    return True


def spike_scan(lv, ts):
    """Best spike candidate: (start index in the clean series) or None.

    A run of the 5-reading smoothed log series above the series' upper
    quartile by 1.45x, whose own upper level clears the levels before
    and after it, with the after level back near the before level
    (recovered), and not decaying like a restart transient.
    """
    n = len(lv)
    if n < 16:
        return None
    # The window's upper quartile, not its median: a duty-cycled series
    # keeps low readings inside a genuine spike, and they must not drag
    # the smoothed level back under the run threshold.
    sm = [quant(lv[max(0, i - 2):i + 3], 0.75) for i in range(n)]
    thr = quant(lv, 0.75) + LOG(1.32)
    best = None
    i = 0
    while i < n:
        if sm[i] <= thr:
            i += 1
            continue
        j = i
        while j + 1 < n and sm[j + 1] > thr:
            j += 1
        a, b = i, j
        i = j + 1
        if b - a + 1 < 3 or ts[b] - ts[a] < 1.5:
            continue
        if a < 5 or n - (b + 1) < 5:
            continue
        pre = lv[:a]
        post = lv[b + 1:]
        run = lv[a:b + 1]
        half = len(run) // 2
        if half >= 2 and med(run[half:]) < med(run[:half]) - LOG(1.4):
            continue  # decays away: a restart transient, not a spike
        pre_hi = quant(pre, 0.75)
        post_hi = quant(post, 0.75)
        run_hi = quant(run, 0.75)
        if run_hi < pre_hi + LOG(1.5):
            continue
        if run_hi < post_hi + LOG(1.35):
            continue
        if abs(post_hi - pre_hi) > LOG(1.55):
            continue  # the level stayed up: not a recovery
        score = run_hi - max(pre_hi, post_hi)
        if best is None or score > best[0]:
            best = (score, a, b)
    if best is None:
        return None
    return best[1], best[2]


def best_split(lv):
    """Split index maximising the upper-level shift, or None.

    Candidate splits sit on block boundaries; segment upper quartiles
    come from binned log-value histograms, so the scan stays fast on
    30000-point series.  The winner is re-measured exactly by the caller.
    """
    n = len(lv)
    lo_v = min(lv)
    hi_v = max(lv)
    if hi_v <= lo_v:
        return None
    nblocks = 90
    bs = max(1, (n + nblocks - 1) // nblocks)
    bounds = list(range(0, n + 1, bs))
    if bounds[-1] != n:
        bounds.append(n)
    nb = 256
    w = (hi_v - lo_v) / nb

    def binof(x):
        k = int((x - lo_v) / w)
        return nb - 1 if k >= nb else k

    hists = []
    cur = [0] * nb
    bi = 0
    for bnd in bounds:
        while bi < bnd:
            cur[binof(lv[bi])] += 1
            bi += 1
        hists.append(cur[:])
    total = hists[-1]

    def q75(hist, count):
        target = 0.75 * count
        acc = 0
        for i, c in enumerate(hist):
            acc += c
            if acc >= target:
                return lo_v + (i + 0.5) * w
        return hi_v

    best = None
    for idx, k in enumerate(bounds):
        if k < 6 or n - k < 7:
            continue
        hb = hists[idx]
        ha = [t - x for t, x in zip(total, hb)]
        d = q75(ha, n - k) - q75(hb, k)
        if best is None or d > best[1]:
            best = (k, d)
    return best


def walk_back_onset(lv, ts, k, pre_med_lv, post_q75_lv):
    """Onset for a persistent change whose split sits at index k.

    The split scan can land early, on a pre-transition creep, so first
    walk forward from the split to the first index whose smoothed level
    reaches the new regime's upper quartile; then walk back from there
    while the smoothed series stays 15% above the old level.  The onset
    is the midpoint between the last reading still at the old level and
    the next one.  Returns (onset_time, onset_index).
    """

    def sm(i):
        return med(lv[max(0, i - 2):i + 3])

    anchor = k
    reach = post_q75_lv - LOG(1.10)
    for i in range(k, len(lv)):
        if sm(i) >= reach:
            anchor = i
            break
    thr = pre_med_lv + LOG(1.15)
    last_below = None
    for i in range(anchor - 1, -1, -1):
        if sm(i) < thr:
            last_below = i
            break
    if last_below is None:
        j = max(anchor - 1, 0)
        return 0.5 * (ts[j] + ts[min(j + 1, len(ts) - 1)]), anchor
    j = last_below
    return 0.5 * (ts[j] + ts[j + 1]), j + 1


def tail_departure(lv, ts, raw_t, raw_inactive):
    """Start index of a clear upward departure in the last 2-5 readings.

    The tail must sit clearly above everything before it and not be
    decaying.  A departure right after inactive readings or a long gap
    looks like a restart transient and does not count.
    """
    n = len(lv)
    for m in (5, 4, 3, 2):
        if n - m < 6:
            continue
        rest = lv[:n - m]
        tail = lv[n - m:]
        rmed = med(rest)
        if med(tail) < rmed + LOG(1.5):
            continue
        if min(tail) < rmed + LOG(1.28):
            continue
        if tail[-1] < tail[0] - LOG(1.25):
            continue  # decaying: transient-like
        start_t = ts[n - m]
        pos = bisect_right(raw_t, start_t) - 1
        if pos >= 0:
            if start_t - raw_t[pos] > 10.0:
                continue  # long silence just before: restart-suspect
            if pos in raw_inactive or (pos - 1 >= 0 and pos - 1 in raw_inactive):
                continue  # floor readings just before: restart-suspect
        return n - m
    return None


def classify(t, v):
    """Return (label, onset_time or None) for one series."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    inactive = find_floor(v)
    active = [(t[i], v[i]) for i in range(n) if i not in inactive]
    # Rules A and B: too few active readings, or too short an active span.
    if len(active) < 15:
        return "insufficient_data", None
    if active[-1][0] - active[0][0] < 14.0:
        return "insufficient_data", None

    glitches = mark_glitches(active)
    clean = [p for i, p in enumerate(active) if i not in glitches]
    unconfirmed = False

    if len(clean) >= 13:
        ts = [p[0] for p in clean]
        lv = [LOG(p[1]) for p in clean]

        spike = spike_scan(lv, ts)
        if spike is not None:
            a, b = spike
            onset = 0.5 * (ts[a - 1] + ts[a])
            if confirmed(active, onset, True, ts[b]):
                return "spike_recovery", onset
            unconfirmed = True

        split = best_split(lv)
        if split is not None:
            k, _ = split
            pre = lv[:k]
            post = lv[k:]
            d_hi = quant(post, 0.75) - quant(pre, 0.75)
            d_med = med(post) - med(pre)
            se = math.sqrt(
                iqr_sigma(pre) ** 2 / len(pre) + iqr_sigma(post) ** 2 / len(post)
            )
            if d_hi >= 0.14 and d_hi >= 4.0 * se and d_med >= 0.08:
                onset, oi = walk_back_onset(lv, ts, k, med(pre), quant(post, 0.75))
                post_seg = lv[oi:]
                label = "step_stable"
                if len(post_seg) >= 8:
                    h = len(post_seg) // 2
                    rise = quant(post_seg[h:], 0.75) - quant(post_seg[:h], 0.75)
                    if rise >= LOG(1.3):
                        label = "sustained_rise"
                if confirmed(active, onset, False, None):
                    return label, onset
                unconfirmed = True

        if tail_departure(lv, ts, t, inactive) is not None:
            return "insufficient_data", None

    if unconfirmed:
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
