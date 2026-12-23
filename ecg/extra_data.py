"""`python -m ecg.extra_data`: do 78 more training records (svdb) make beat classification better and more stable?

Every choice is made by cross-validation on DS1 patients; DS2 and INCART are only scored with the result.
Writes reports/extra_data.md.
"""
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

from . import classify as C
from .data import CLASSES, DS1_CLEAN, DS2, INCART, INCART_RECORDS, load_incart, load_record, load_svdb, svdb_records

REPORT = Path(__file__).resolve().parent.parent / "reports" / "extra_data.md"
CV_SEEDS = range(3)
DRAWS = 16
# Written after the run of 2026-12-22; re-read it if the numbers above it ever change.
CONCLUSIONS = """
## Conclusions

1. **More stable.** With svdb the result depends far less on which training patients happen to be drawn.
2. **Not better.** On DS2 the change in macro-F1 cannot be told from zero. On INCART it is clearly worse.
3. **Cross-validation was misleading.** It promised a gain, mostly on S, that did not carry over. With svdb the model
   finds more S beats, but raises many more false S alarms.
4. **F is untouched.** svdb has almost no F beats.

By the rule set beforehand (choose on DS1 cross-validation) svdb would go into the model. The main results keep DS1-only
training as the standard, comparable protocol, and that decision was made after seeing these results. No further variant
was tried, because tuning against DS2 or INCART now would make them training data.

## Caveats

* Possible reasons for the extra false alarms, none of them tested: a much higher share of S beats in svdb, an unknown
  lead (the headers only say ECG1/ECG2), a 128 Hz sampling rate, and annotations that sit slightly off the R peak.
* PhysioNet does not say how many patients svdb has or whether any of them are also in mitdb.
* The INCART interval resamples 75 records, but they come from 32 patients, so it is too narrow.
"""


def _features(loader, rec, detected):
    loaded = loader(rec)
    X, y = C.detected_beat_features(*loaded)[:2] if detected else C.beat_features(*loaded)
    return X, y, np.full(len(y), str(rec))


def load(pool, loader, records, detected=False):
    parts = pool(delayed(_features)(loader, r, detected) for r in records)
    return tuple(np.concatenate(z) for z in zip(*parts, strict=True))


def join(a, b):
    return tuple(np.concatenate(z) for z in zip(a, b, strict=True))


def macro(cm):
    """Macro-F1 over N/S/V/F from a 5-class confusion matrix."""
    return float(np.mean(2 * np.diag(cm)[:4] / np.maximum(cm.sum(0) + cm.sum(1), 1)[:4]))


def _cv_fold(train, extra, seed, i):
    X, y, g = train
    fit, held = list(GroupKFold(5, shuffle=True, random_state=seed).split(X, y, g))[i]
    part = (X[fit], y[fit])
    if extra is not None:
        part = join(part, extra[:2])
    return confusion_matrix(y[held], C.train_ml(*part).predict(X[held]), labels=CLASSES)


def cross_validate(pool, train, extra):
    """Confusion matrix over all held-out DS1 patients, one per fold assignment."""
    cms = pool(delayed(_cv_fold)(train, extra, s, i) for s in CV_SEEDS for i in range(5))
    return [sum(cms[5 * k:5 * k + 5]) for k in range(len(CV_SEEDS))]


def _predict(train, tests):
    model = C.train_ml(*train[:2])
    return [model.predict(t[0]) for t in tests]


def _patient_draw(train, test, seed):
    """Macro-F1 on the test set after resampling the training records with replacement."""
    X, y, g = train
    recs = np.unique(g)
    pick = np.random.default_rng(seed).choice(recs, len(recs))
    idx = np.concatenate([np.flatnonzero(g == r) for r in pick])
    return macro(confusion_matrix(test[1], C.train_ml(X[idx], y[idx]).predict(test[0]), labels=CLASSES))


def paired_interval(test, pred_a, pred_b, n=2000):
    """95 % interval of macro-F1(b) - macro-F1(a) when whole test records are resampled."""
    _, y, g = test
    a, b = (np.array([confusion_matrix(y[g == r], p[g == r], labels=CLASSES) for r in np.unique(g)])
            for p in (pred_a, pred_b))
    rng = np.random.default_rng(0)
    draws = [rng.integers(len(a), size=len(a)) for _ in range(n)]
    return np.percentile([macro(b[i].sum(0)) - macro(a[i].sum(0)) for i in draws], [2.5, 97.5])


def main():
    if not svdb_records():
        raise SystemExit("data/svdb is missing, run `python -m ecg.download svdb`")
    with Parallel(n_jobs=4) as pool:
        ds1, ds2 = load(pool, load_record, DS1_CLEAN), load(pool, load_record, DS2)
        ds1_det, ds2_det = load(pool, load_record, DS1_CLEAN, True), load(pool, load_record, DS2, True)
        extra = {"DS1 + svdb at its reference positions": load(pool, load_svdb, svdb_records()),
                 "DS1 + svdb at detected peaks": load(pool, load_svdb, svdb_records(), True)}

        # 1. choose on DS1 patients only
        cv = {"DS1 only": cross_validate(pool, ds1, None)}
        cv |= {name: cross_validate(pool, ds1, e) for name, e in extra.items()}
        cv_mean = {name: np.mean([macro(cm) for cm in cms]) for name, cms in cv.items()}
        chosen = max(extra, key=cv_mean.get)
        sv = extra[chosen]

        # 2. score the chosen variant
        tests = [("DS2, reference positions", ds1, ds2), ("DS2, end to end", ds1_det, ds2_det)]
        if (INCART / "I75.dat").exists():
            tests.append(("INCART, reference positions", ds1, load(pool, load_incart, INCART_RECORDS)))
        before = [_predict(tr, [te])[0] for _, tr, te in tests]
        after = [_predict(join(tr, sv), [te])[0] for _, tr, te in tests]

        # 3. spread over resampled training patients
        spread = []
        for name, tr, te in tests[:2]:
            vals = pool(delayed(_patient_draw)(t, te, s) for t in (tr, join(tr, sv)) for s in range(DRAWS))
            spread.append((name, vals[:DRAWS], vals[DRAWS:]))

    count = {c: int((sv[1] == c).sum()) for c in CLASSES}
    out = ["# More training patients: the MIT-BIH Supraventricular Arrhythmia Database", "",
           "Generated by `uv run python -m ecg.extra_data`; do not edit by hand.", "",
           f"[svdb](https://physionet.org/content/svdb/1.0.0/) adds {len(svdb_records())} half-hour records to the "
           f"{len(DS1_CLEAN)} of DS1: " + ", ".join(f"{c} {n}" for c, n in count.items()) + " beats.", "",
           "## Choice, on DS1 patients only", "",
           f"5-fold GroupKFold, {len(CV_SEEDS)} fold assignments; svdb is only ever added to the training folds.", "",
           "| Training data | Macro-F1 per assignment | Mean | Mean S F1 |", "|---|---|---|---|"]
    for name, cms in cv.items():
        s_f1 = np.mean([2 * cm[1, 1] / (cm[1].sum() + cm[:, 1].sum()) for cm in cms])
        out.append(f"| {name} | {', '.join(f'{macro(cm):.3f}' for cm in cms)} | {cv_mean[name]:.3f} | {s_f1:.3f} |")
    out += ["", f"Chosen: **{chosen}**.", "", "## Held-out results", "",
            "| Test | Training | Macro-F1 | N F1 | S F1 (Se / PPV) | V F1 | F F1 |", "|---|---|---|---|---|---|---|"]
    for (name, _, te), a, b in zip(tests, before, after, strict=True):
        for label, p in (("DS1", a), ("DS1 + svdb", b)):
            m = C.metrics(te[1], p)
            f = m["f1"]
            out.append(f"| {name} | {label} | {m['macro_f1_nsvf']:.3f} | {f[0]:.3f} | {f[1]:.3f} "
                       f"({m['recall'][1]:.3f} / {m['precision'][1]:.3f}) | {f[2]:.3f} | {f[3]:.3f} |")
    out += ["", "Change in macro-F1, 95 % interval over resampled test records:", ""]
    for (name, _, te), a, b in zip(tests, before, after, strict=True):
        lo, hi = paired_interval(te, a, b)
        d = C.metrics(te[1], b)["macro_f1_nsvf"] - C.metrics(te[1], a)["macro_f1_nsvf"]
        out.append(f"* {name}: {d:+.3f} ({lo:+.3f} to {hi:+.3f})")
    out += ["", "## Stability", "",
            f"Training records resampled with replacement, {DRAWS} draws, macro-F1 on DS2:", "",
            "| Test | Training | Mean | SD | Min | Max |", "|---|---|---|---|---|---|"]
    for name, a, b in spread:
        for label, v in (("DS1", a), ("DS1 + svdb", b)):
            out.append(f"| {name} | {label} | {np.mean(v):.3f} | {np.std(v, ddof=1):.3f} "
                       f"| {min(v):.3f} | {max(v):.3f} |")
    REPORT.write_text("\n".join(out) + "\n" + CONCLUSIONS)
    print(f"chosen: {chosen}; wrote {REPORT}")


if __name__ == "__main__":
    main()
