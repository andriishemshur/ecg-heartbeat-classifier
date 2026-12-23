"""AAMI beat classification at annotated R positions: rule baseline and gradient boosting."""
import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .data import AAMI, CLASSES, beats, load_record
from .detect import bandpass, detect_r_peaks, match_pairs

WIN = (-0.250, 0.400)  # s around R
N_MORPH = 20
QRS_WIDE_MS = 120
PREMATURE = 0.85  # pre-RR below this fraction of the local mean RR = premature

FEATURES = ["pre_rr", "post_rr", "local_rr", "mean_rr", "pre_local", "post_pre", "qrs_ms"] + [
    f"m{i}" for i in range(N_MORPH)
] + ["post_local", "next_local", "pre_next", "pre_dev"]  # rhythm after the beat; added by DS1 CV 0.527 -> 0.553
MORPH = slice(7, 7 + N_MORPH)


def qrs_width_ms(f, r, fs):
    """Width of the region around r where |5-15 Hz band-passed| stays above 50 % of its local max.

    A width proxy, not a clinical QRS duration.
    """
    h = int(0.150 * fs)
    lo, hi = max(0, r - h), min(len(f), r + h)
    a = np.abs(f[lo:hi])
    above = np.flatnonzero(a > 0.5 * a.max())
    return (above[-1] - above[0]) / fs * 1000


def cut_beats(sig, fs, positions):
    """Cut a fixed window around each R position; sample -int(WIN[0] * fs) of every window is the R position.

    Returns (windows, kept): kept indexes the positions that have both neighbours and a full window.
    """
    positions = np.asarray(positions, dtype=int)
    w0, w1 = int(WIN[0] * fs), int(WIN[1] * fs)
    kept = np.array([k for k in range(1, len(positions) - 1)
                     if positions[k] + w0 >= 0 and positions[k] + w1 < len(sig)], dtype=int)
    return sig[positions[kept][:, None] + np.arange(w0, w1 + 1)], kept


def normalise_past(X, window):
    """Per-patient normalisation from past beats only: RR over the mean pre-RR of the `window` beats before this one,
    morphology minus their median beat, scaled by their median peak. The first 8 beats share one warm-up block."""
    X, raw = X.copy(), X
    for i in range(len(X)):
        ref = raw[max(0, i - window):i] if i >= 8 else raw[:8]
        mean_rr, m = ref[:, 0].mean(), ref[:, MORPH]
        X[i, 0:3] = raw[i, 0:3] / mean_rr
        X[i, 3] = mean_rr
        X[i, MORPH] = (raw[i, MORPH] - np.median(m, axis=0)) / np.median(np.abs(m).max(axis=1))
    return X


def features_at(sig, fs, positions, past=None):
    """Feature matrix for beats at the given R positions (sorted samples).

    Returns (X, kept): kept indexes the positions that have both neighbours and a full window.
    past=None normalises over the whole record (offline); past=n uses only the n previous beats.
    """
    positions = np.asarray(positions)
    b, a = butter(2, [0.5 / (fs / 2), 40 / (fs / 2)], btype="band")
    clean = filtfilt(b, a, sig)
    qrs_f = bandpass(sig, fs)
    rr = np.diff(positions) / fs * 1000
    mean_rr = rr.mean()  # whole-record mean, unlabelled information only
    windows, kept = cut_beats(clean, fs, positions)
    idx = np.linspace(0, windows.shape[1] - 1, N_MORPH).round().astype(int)
    X = []
    for k, window in zip(kept, windows, strict=True):
        r = positions[k]
        pre, post = rr[k - 1], rr[k]
        local = rr[max(0, k - 10):k].mean()
        nxt = rr[k:k + 10].mean()  # the following beats
        X.append([pre, post, local, mean_rr, pre / local, post / pre, qrs_width_ms(qrs_f, r, fs),
                  *window[idx], post / local, nxt / local, pre / nxt, (pre - local) / local])
    X = np.asarray(X)
    if past:
        return normalise_past(X, past), kept
    # Per-record normalisation (labels never used): RR in units of the record's mean RR,
    # morphology minus the record's median beat, scaled by its median peak amplitude.
    # Chosen by DS1 GroupKFold (macro-F1 0.41 -> 0.53), not by looking at DS2.
    X[:, 0:3] /= mean_rr
    m = X[:, MORPH]
    X[:, MORPH] = (m - np.median(m, axis=0)) / np.median(np.abs(m).max(axis=1))
    return X, kept


def beat_features(sig, fs, samples, symbols, past=None):
    """X and AAMI labels y for every usable beat of one record, at the reference R positions."""
    samples, symbols = beats(samples, symbols)
    X, kept = features_at(sig, fs, samples, past)
    return X, np.array([AAMI[s] for s in symbols[kept]])


def detected_beat_features(sig, fs, samples, symbols):
    """End to end: features at *detected* R peaks, labelled by the matched reference beat (+-150 ms).

    Returns (X, y, n_unmatched, missed): unmatched detections have no label and are left out of X;
    missed lists the AAMI classes of reference beats the detector did not find.
    """
    ref, sym = beats(samples, symbols)
    det = detect_r_peaks(sig, fs)
    pairs = match_pairs(ref, det, fs)
    label = {j: AAMI[sym[i]] for i, j in pairs}
    X, kept = features_at(sig, fs, det)
    keep = np.array([k in label for k in kept], dtype=bool)
    found = {i for i, _ in pairs}
    missed = [AAMI[s] for i, s in enumerate(sym) if i not in found]
    return X[keep], np.array([label[k] for k in kept[keep]]), int((~keep).sum()), missed


def dataset(records, end_to_end=False):
    Xs, ys, g = [], [], []
    for rec in records:
        loaded = load_record(rec)
        X, y = detected_beat_features(*loaded)[:2] if end_to_end else beat_features(*loaded)
        Xs.append(X)
        ys.append(y)
        g += [rec] * len(y)
    return np.vstack(Xs), np.concatenate(ys), np.asarray(g)


def baseline_predict(X):
    """Rules: wide QRS -> V; premature narrow beat -> S; everything else -> N."""
    qrs = X[:, FEATURES.index("qrs_ms")]
    pre_local = X[:, FEATURES.index("pre_local")]
    return np.where(qrs > QRS_WIDE_MS, "V", np.where(pre_local < PREMATURE, "S", "N"))


def train_ml(X, y):
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=0).fit(X, y)


def metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    head = CLASSES.index("Q")
    macro = float(np.mean(np.delete(f, head)))  # headline over N/S/V/F
    # N/S/V only: for comparison with papers that leave F out. F beats still count as errors when called N, S or V.
    three = float(np.mean(f[:3]))
    return {"macro_f1_nsv": three, "cm": cm, "precision": p, "recall": r, "f1": f, "support": n, "macro_f1_nsvf": macro}
