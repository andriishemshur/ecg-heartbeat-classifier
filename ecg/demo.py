"""`python -m ecg.demo`: build demo/index.html, one offline page showing the classifier on six DS2 excerpts.

The page embeds ECG excerpts, so demo/ is gitignored like data/. Model, temperature and threshold are those of
ecg.reliability: trained and set on DS1 patients only.
"""
import base64
import json
from pathlib import Path

import numpy as np
from joblib import Parallel
from scipy.signal import resample_poly

from . import classify as C
from .data import AAMI, DS1_CLEAN, DS2, beats, load_record
from .extra_data import load
from .reliability import calibrate, soften

ROOT = Path(__file__).resolve().parent.parent
MINUTES = 5
DOWN = 3  # 360 -> 120 Hz, enough for the screen
RECORDS = {100: "almost every beat right", 200: "many ventricular beats", 202: "many false S alarms",
           213: "nearly all fusion beats of the test set", 219: "false S alarms on normal beats",
           232: "most supraventricular beats of the test set"}


def busiest_window(times, abnormal, length, total):
    """Start (s, whole minutes) of the `length` s window with the most abnormal reference beats; earliest on ties."""
    starts = range(0, int(total - length) + 1, 60)
    return max(starts, key=lambda s: (abnormal & (times >= s) & (times < s + length)).sum())


def excerpt(rec, model, t):
    sig, fs, samples, symbols = load_record(rec)
    pos, sym = beats(samples, symbols)
    X, kept = C.features_at(sig, fs, pos)
    true, times = np.array([AAMI[s] for s in sym[kept]]), pos[kept] / fs
    proba = soften(model.predict_proba(X), t)
    pred = model.classes_[proba.argmax(1)]
    start = busiest_window(times, true != "N", MINUTES * 60, len(sig) / fs)
    part = sig[int(start * fs):int((start + MINUTES * 60) * fs)]
    small = np.clip(resample_poly(part, 1, DOWN) * 1000, -32768, 32767).astype("<i2")  # microvolts
    inside = np.flatnonzero((times >= start) & (times < start + MINUTES * 60))
    return {"id": rec, "note": RECORDS[rec], "start": int(start), "fs": fs // DOWN,
            "n": len(true), "wrong": round(float((pred != true).mean()), 4),
            "sig": base64.b64encode(small.tobytes()).decode(),
            "beats": [[round(float(times[i] - start), 3), true[i], pred[i], *np.round(proba[i], 4).tolist()]
                      for i in inside]}


def main():
    with Parallel(n_jobs=4) as pool:
        train, test = load(pool, load_record, DS1_CLEAN), load(pool, load_record, DS2)
    _, t, threshold = calibrate(*train)
    model = C.train_ml(*train[:2])
    proba = soften(model.predict_proba(test[0]), t)
    conf, right = proba.max(1), model.classes_[proba.argmax(1)] == test[1]
    # all of DS2 at every slider position: [share referred, share of errors caught]
    grid = [[round(float((conf < c).mean()), 4), round(float((conf < c)[~right].mean()), 4)]
            for c in np.arange(300, 1000) / 1000]
    payload = {"classes": model.classes_.tolist(), "threshold": round(float(threshold), 3), "grid": grid,
               "ds2": len(right), "minutes": MINUTES, "records": [excerpt(r, model, t) for r in RECORDS]}
    out = ROOT / "demo" / "index.html"
    out.parent.mkdir(exist_ok=True)
    page = (Path(__file__).parent / "demo_template.html").read_text()
    out.write_text(page.replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB), threshold {threshold:.3f}, "
          f"DS2 referred {(conf < threshold).mean():.1%}, errors caught {(conf < threshold)[~right].mean():.0%}")


if __name__ == "__main__":
    main()
