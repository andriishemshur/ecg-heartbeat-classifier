"""Time- and frequency-domain HRV (Task Force 1996 style) on normal-to-normal intervals."""
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import welch

from .data import AAMI


def nn_intervals(samples, symbols, fs, lo=300, hi=2000):
    """RR intervals in ms between consecutive N-class beats, dropping physiologically implausible ones.

    Returns (t_s, rr_ms): time of each interval's second beat and the interval itself.
    """
    samples = np.asarray(samples)
    is_n = np.array([AAMI.get(s) == "N" for s in symbols])
    rr = np.diff(samples) / fs * 1000
    ok = is_n[1:] & is_n[:-1] & (rr >= lo) & (rr <= hi)
    return samples[1:][ok] / fs, rr[ok]


def time_domain(rr_ms):
    rr = np.asarray(rr_ms, float)
    d = np.diff(rr)
    return {
        "hr_bpm": 60000 / rr.mean(),
        "sdnn_ms": rr.std(ddof=1),
        "rmssd_ms": np.sqrt(np.mean(d ** 2)),
        "pnn50_pct": 100 * np.mean(np.abs(d) > 50),
    }


def freq_domain(t_s, rr_ms, fs_resample=4.0):
    """LF (0.04-0.15 Hz), HF (0.15-0.4 Hz) power in ms^2 from Welch on cubic-resampled RR."""
    t_s, rr = np.asarray(t_s, float), np.asarray(rr_ms, float)
    tt = np.arange(t_s[0], t_s[-1], 1 / fs_resample)
    x = interp1d(t_s, rr, kind="cubic")(tt)
    f, p = welch(x - x.mean(), fs=fs_resample, nperseg=min(len(x), 256 * int(fs_resample)))

    def band(a, b):
        return np.trapezoid(p[(f >= a) & (f < b)], f[(f >= a) & (f < b)])

    lf, hf = band(0.04, 0.15), band(0.15, 0.40)
    return {"lf_ms2": lf, "hf_ms2": hf, "lf_hf": lf / hf}, (f, p)


def short_segments(samples, symbols, fs, length_s=300, min_normal=0.9):
    """Split a record into consecutive 5-min windows and keep those suitable for HRV.

    A window is kept if at least `min_normal` of its beats are AAMI N and its NN intervals
    cover at least 80 % of the window. Returns a list of (t_s, rr_ms) per kept window.
    """
    samples, symbols = np.asarray(samples), np.asarray(symbols)
    is_beat = np.array([s in AAMI for s in symbols])
    samples, symbols = samples[is_beat], symbols[is_beat]
    t_all, rr_all = nn_intervals(samples, symbols, fs)
    out = []
    t0, end = samples[0] / fs, samples[-1] / fs
    while t0 + length_s <= end:
        in_win = (samples / fs >= t0) & (samples / fs < t0 + length_s)
        normal = np.mean([AAMI[s] == "N" for s in symbols[in_win]]) if in_win.any() else 0
        sel = (t_all >= t0) & (t_all < t0 + length_s)
        if normal >= min_normal and rr_all[sel].sum() / 1000 >= 0.8 * length_s:
            out.append((t_all[sel], rr_all[sel]))
        t0 += length_s
    return out
