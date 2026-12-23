"""Simplified Pan-Tompkins R-peak detector and a one-to-one beat matcher."""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def bandpass(sig, fs, lo=5.0, hi=15.0):
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def detect_r_peaks(sig, fs, k=0.3, searchback=True, twave=True):
    """Band-pass 5-15 Hz -> derivative -> square -> 150 ms moving integration -> find_peaks.

    Threshold: k x the 90th percentile of the integrated signal in each 10 s window.
    k = 0.3 with search-back was chosen on DS1 only (fewest FP + FN of k in 0.2..0.4); DS2 is held out.
    Search-back (as in Pan-Tompkins): if an RR gap exceeds 1.66 x the mean of the last 8 RR,
    take the largest integrated peak inside the gap that clears half the threshold.
    Simplification: one threshold instead of Pan-Tompkins' separate signal and noise levels.
    """
    f = bandpass(sig, fs)
    e = np.gradient(f) ** 2
    w = int(0.150 * fs)
    mwi = np.convolve(e, np.ones(w) / w, mode="same")
    win = int(10 * fs)
    thr = np.empty_like(mwi)
    for i in range(0, len(mwi), win):
        thr[i:i + win] = k * np.percentile(mwi[i:i + win], 90)
    refractory = int(0.200 * fs)
    peaks, _ = find_peaks(mwi, height=thr, distance=refractory)
    if searchback and len(peaks) > 9:
        cand, _ = find_peaks(mwi, height=thr / 2, distance=refractory)
        found = []
        for j in range(8, len(peaks)):
            gap = peaks[j] - peaks[j - 1]
            if gap > 1.66 * np.mean(np.diff(peaks[j - 8:j])):
                inside = cand[(cand > peaks[j - 1] + refractory) & (cand < peaks[j] - refractory)]
                if len(inside):
                    found.append(inside[np.argmax(mwi[inside])])
        peaks = np.sort(np.concatenate([peaks, np.asarray(found, dtype=int)]))
    if twave:
        # T-wave check (Pan-Tompkins 1985, parameters as published, not tuned): a peak less than 360 ms
        # after the kept one before it is dropped if its steepest slope is under half of that beat's slope.
        slope = np.abs(np.gradient(f))
        h = int(0.075 * fs)
        kept = []
        for p in peaks:
            s_p = slope[max(0, p - h):p + h].max()
            if kept and p - kept[-1][0] < int(0.360 * fs) and s_p < 0.5 * kept[-1][1]:
                continue
            kept.append((p, s_p))
        peaks = np.asarray([p for p, _ in kept], dtype=int)
    # refine: largest |band-passed| sample within +-75 ms (the MWI peak lags/smears the R wave)
    r = int(0.075 * fs)
    out = []
    for p in peaks:
        lo, hi = max(0, p - r), min(len(sig), p + r + 1)
        out.append(lo + int(np.argmax(np.abs(f[lo:hi]))))
    return np.unique(np.asarray(out, dtype=int))


def match_pairs(ref, det, fs, tol=0.150):
    """Greedy one-to-one matching of sample indices within +-tol s.

    Returns (i_ref, j_det) index pairs into the sorted arrays.
    """
    ref, det = np.sort(ref), np.sort(det)
    t = tol * fs
    i = j = 0
    pairs = []
    while i < len(ref) and j < len(det):
        d = det[j] - ref[i]
        if abs(d) <= t:
            pairs.append((i, j))
            i += 1
            j += 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return pairs


def match(ref, det, fs, tol=0.150):
    """(tp, fp, fn) of a one-to-one matching within +-tol s."""
    tp = len(match_pairs(ref, det, fs, tol))
    return tp, len(det) - tp, len(ref) - tp
