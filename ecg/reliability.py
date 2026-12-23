"""`python -m ecg.reliability`: where the classifier fails, whether it knows, and what past-only normalisation costs.

Temperature, referral threshold and window are set on DS1 patients only. The headline model is not changed.
Writes reports/reliability.md and reports/figures/reliability.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupKFold

from . import classify as C
from .data import DS1_CLEAN, DS2, INCART, INCART_RECORDS, load_incart, load_record
from .extra_data import cross_validate, macro, paired_interval

REPORTS = Path(__file__).resolve().parent.parent / "reports"
FIGURES = REPORTS / "figures"
WINDOWS = {"whole record (headline model)": None, "previous 32 beats": 32, "previous 300 beats": 300}
KEEP = 0.90  # the threshold is set so that this share of held-out DS1 beats is classified automatically

# Written after the run of 2026-12-23; re-read it if the numbers above it ever change.
CONCLUSIONS = """
## Conclusions

1. **S and F scores on DS2 rest on one patient each.** Most true S beats and nearly all F beats come from a single
   record, so these per-class scores say little about patients in general. False S alarms are concentrated too.
2. **Referral is useful.** Sending the least confident beats to a human removes about half of all errors on DS2 and on
   INCART for well under a tenth of the beats. V beats are rarely wrong without being flagged.
3. **Referral is not a safety net.** Part of the S beats and most F beats are still wrong with high confidence.
4. **Calibration does not travel.** The temperature fits DS1 patients, but on DS2 the model stays overconfident and
   scaling hardly helps.
5. **Past-only normalisation costs nothing measurable.** The interval includes zero on both test sets. The headline
   model keeps whole-record normalisation: that was decided before the run, and DS2 has been looked at too often to
   pick a winner on it.
"""


def _features(loader, rec):
    """One record under every normalisation: ({window: X}, y, record name)."""
    loaded = loader(rec)
    Xs = {w: C.beat_features(*loaded, past=w) for w in WINDOWS.values()}
    y = Xs[None][1]
    return {w: X for w, (X, _) in Xs.items()}, y, np.full(len(y), str(rec))


def load(pool, loader, records):
    parts = pool(delayed(_features)(loader, r) for r in records)
    y, g = (np.concatenate([p[i] for p in parts]) for i in (1, 2))
    return {w: (np.vstack([p[0][w] for p in parts]), y, g) for w in WINDOWS.values()}


def soften(proba, t):
    """Temperature scaling: softmax(log p / t). Never changes which class is the most likely."""
    z = np.log(np.clip(proba, 1e-12, 1)) / t
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def fit_temperature(proba, y, classes):
    col = np.searchsorted(classes, y)

    def nll(t):
        return -np.log(np.clip(soften(proba, t)[np.arange(len(y)), col], 1e-12, 1)).mean()

    return minimize_scalar(nll, bounds=(0.2, 20), method="bounded").x


def calibrate(X, y, g):
    """(held-out probabilities, temperature, referral threshold) from cross-validation over training patients."""
    classes = np.unique(y)
    oof = np.zeros((len(y), len(classes)))
    for fit, held in GroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        fold = C.train_ml(X[fit], y[fit])
        # a rare class can be missing from a training fold; its probability then stays 0
        oof[np.ix_(held, np.searchsorted(classes, fold.classes_))] = fold.predict_proba(X[held])
    t = fit_temperature(oof, y, classes)
    return oof, t, np.quantile(soften(oof, t).max(1), 1 - KEEP)


def bins(conf, right, n=10):
    """(mean confidence, accuracy, count) per equal-width confidence bin that is not empty."""
    b = np.minimum((conf * n).astype(int), n - 1)
    return np.array([(conf[b == k].mean(), right[b == k].mean(), (b == k).sum()) for k in np.unique(b)])


def ece(conf, right):
    """Expected calibration error: mean |confidence - accuracy| over the bins, weighted by their size."""
    b = bins(conf, right)
    return float(np.sum(np.abs(b[:, 0] - b[:, 1]) * b[:, 2]) / b[:, 2].sum())


def curve(conf, right):
    """(share referred, error rate on the rest) when the least confident beats are referred first."""
    order = np.argsort(-conf, kind="stable")
    err = np.cumsum(~right[order]) / np.arange(1, len(conf) + 1)
    return 1 - np.arange(1, len(conf) + 1) / len(conf), err


def per_record(y, pred, g):
    def ratio(a, b):
        return f"{a / b:.2f}" if b else "–"

    out = ["| Record | N | S | V | F | Wrong | S Se | S PPV | V Se | V PPV |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in np.unique(g):
        t, p = y[g == r], pred[g == r]
        cells = [str((t == c).sum()) for c in "NSVF"] + [f"{(t != p).mean():.1%}"]
        for c in "SV":
            hit = ((t == c) & (p == c)).sum()
            cells += [ratio(hit, (t == c).sum()), ratio(hit, (p == c).sum())]
        out.append(f"| {r} | " + " | ".join(cells) + " |")
    return out


def top(mask, g, k=2):
    recs, n = np.unique(g[mask], return_counts=True)
    o = np.argsort(-n)[:k]
    source = f"record{'s' if k > 1 else ''} " + ", ".join(recs[o])
    return f"{n[o].sum()} of {n.sum()} ({n[o].sum() / n.sum():.0%}) from {source}"


def plot(before, after, right, curves, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    a1.plot([0, 1], [0, 1], color="#9c9c9c", lw=1, ls="--")
    for conf, label, color in ((before, "before scaling", "#f47230"), (after, "after scaling", "#257de0")):
        b = bins(conf, right)
        a1.plot(b[:, 0], b[:, 1], "o-", lw=2, ms=6, color=color, label=label)
    a1.set(xlim=(0.2, 1.02), ylim=(0, 1.02), xlabel="model confidence", ylabel="share correct",
           title="Calibration on DS2 (dashed: perfect)")
    a1.legend(frameon=False, loc="lower right")
    for (name, (x, e), (px, pe)), color in zip(curves, ("#257de0", "#f47230", "#00b894"), strict=False):
        keep = x <= 0.5
        a2.plot(x[keep] * 100, e[keep] * 100, lw=2, color=color, label=name)
        a2.plot(px * 100, pe * 100, "o", ms=8, color=color, mec="white", mew=2)
    a2.set(xlabel="beats referred to a human (%)", ylabel="wrong among the rest (%)", xlim=(0, 50), ylim=(0, None),
           title="Referring the least confident beats\n(dots: threshold set on DS1)")
    a2.legend(frameon=False)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    with Parallel(n_jobs=4) as pool:
        ds1 = load(pool, load_record, DS1_CLEAN)
        tests = {"DS2": load(pool, load_record, DS2)}
        if (INCART / "I75.dat").exists():
            tests["INCART"] = load(pool, load_incart, INCART_RECORDS)
        cv = {name: [macro(cm) for cm in cross_validate(pool, ds1[w], None)] for name, w in WINDOWS.items()}
    past = max((n for n, w in WINDOWS.items() if w), key=lambda n: np.mean(cv[n]))

    # calibration and referral: temperature and threshold from held-out DS1 patients
    X1, y1, g1 = ds1[None]
    model = C.train_ml(X1, y1)
    oof, t, threshold = calibrate(X1, y1, g1)

    sets = {"held-out DS1 patients (CV)": (y1, oof)}
    sets |= {name: (d[None][1], model.predict_proba(d[None][0])) for name, d in tests.items()}
    cal, ref, fate, curves = [], [], [], []
    for name, (y, proba) in sets.items():
        pred, conf = model.classes_[proba.argmax(1)], soften(proba, t).max(1)
        right, keep = pred == y, conf >= threshold
        cal.append(f"| {name} | {right.mean():.3f} | {proba.max(1).mean():.3f} | {conf.mean():.3f} "
                   f"| {ece(proba.max(1), right):.3f} | {ece(conf, right):.3f} |")
        ref.append(f"| {name} | {1 - keep.mean():.1%} | {1 - right.mean():.1%} | {1 - right[keep].mean():.1%} "
                   f"| {(~right & ~keep).sum() / (~right).sum():.0%} | {C.metrics(y, pred)['macro_f1_nsv']:.3f} "
                   f"| {C.metrics(y[keep], pred[keep])['macro_f1_nsv']:.3f} |")
        for c in "SVF":
            m = y == c
            fate.append(f"| {name} | {c} | {m.sum()} | {(right & keep)[m].mean():.0%} | {(~keep)[m].mean():.0%} "
                        f"| {(~right & keep)[m].mean():.0%} |")
        curves.append((name, curve(conf, right), (1 - keep.mean(), 1 - right[keep].mean())))
        if name == "DS2":
            plot_args = (proba.max(1), conf, right)
            y2, pred2, g2 = y, pred, tests["DS2"][None][2]
    plot(*plot_args, curves, FIGURES / "reliability.png")

    out = ["# Reliability: where the classifier fails and whether it knows", "",
           "Generated by `uv run python -m ecg.reliability`; do not edit by hand. "
           "Gradient boosting, reference R positions, trained on DS1 without record 201.", "",
           "## Per record on DS2", "", *per_record(y2, pred2, g2), "",
           f"* True S beats: {top(y2 == 'S', g2, 1)}.",
           f"* True F beats: {top(y2 == 'F', g2, 1)}.",
           f"* False S alarms: {top((pred2 == 'S') & (y2 != 'S'), g2)}.", "",
           "## Calibration", "",
           f"One temperature ({t:.2f}), fitted on held-out DS1 patients. "
           "It changes confidence, never the predicted class. "
           "ECE is the mean gap between confidence and accuracy.", "",
           "| Beats | Accuracy | Confidence before | after | ECE before | after |",
           "|---|---|---|---|---|---|", *cal, "",
           "## Referring uncertain beats to a human", "",
           f"Beats with calibrated confidence below {threshold:.3f} are referred. "
           f"The threshold keeps {KEEP:.0%} of held-out DS1 beats; "
           "nothing guarantees the same share or error rate on other patients.", "",
           "| Beats | Referred | Wrong, all | Wrong, not referred | Errors caught "
           "| Macro-F1 (N/S/V), all | not referred |",
           "|---|---|---|---|---|---|---|", *ref, "",
           "What happens to the abnormal beats:", "",
           "| Beats | Class | Count | Correct automatically | Referred | Wrong and not referred |",
           "|---|---|---|---|---|---|", *fate, "", "![Calibration and referral](figures/reliability.png)", "",
           "## Normalisation from past beats only", "",
           "The headline model normalises each record over its whole length, which needs the full recording. "
           "Here only earlier beats are used. Some features still look up to 10 beats ahead, "
           "so this is near-online, not instant.", "",
           "| Normalisation | CV macro-F1 (N/S/V/F) on DS1, three fold assignments | Mean |", "|---|---|---|"]
    out += [f"| {n} | {', '.join(f'{v:.3f}' for v in vs)} | {np.mean(vs):.3f} |" for n, vs in cv.items()]
    out += ["", f"Window chosen on DS1: **{past}**.", "",
            "| Test | Whole record | Past only | Change, 95 % interval over test records |", "|---|---|---|---|"]
    past_model = C.train_ml(*ds1[WINDOWS[past]][:2])
    for name, d in tests.items():
        a, b = model.predict(d[None][0]), past_model.predict(d[WINDOWS[past]][0])
        fa, fb = (C.metrics(d[None][1], p)["macro_f1_nsvf"] for p in (a, b))
        lo, hi = paired_interval(d[None], a, b)
        out.append(f"| {name} | {fa:.3f} | {fb:.3f} | {fb - fa:+.3f} ({lo:+.3f} to {hi:+.3f}) |")
    (REPORTS / "reliability.md").write_text("\n".join(out) + "\n" + CONCLUSIONS)
    for row in ref:
        print(row)


if __name__ == "__main__":
    main()
