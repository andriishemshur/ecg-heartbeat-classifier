"""`python -m ecg.experiment`: logistic regression and random forest baselines, logged to local MLflow.

Detected R peaks -> cut beats -> RR and simple morphology features -> AAMI N/S/V/F, inter-patient.
Writes reports/baseline.md and logs to mlruns/. Settings were fixed in advance; nothing is tuned on DS2.
"""
import os
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"  # before the import: everything stays on this machine
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import classify as C
from .data import DS1, DS1_CLEAN, DS2, PATIENT, load_record

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
LABELS = ["N", "S", "V", "F"]
USED = ["pre_rr", "post_rr", "local_rr", "qrs_ms"] + [f"m{i}" for i in range(C.N_MORPH)]
COLS = [C.FEATURES.index(f) for f in USED]
MODELS = {
    "Majority class (always N)": lambda: DummyClassifier(strategy="most_frequent"),
    # the scaler sits inside the pipeline, so it is fitted on training patients only, in every CV fold too
    "Logistic regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
    "Random forest": lambda: RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample", n_jobs=6, random_state=0),
}


def check_no_leak(train, test):
    shared = {PATIENT[r] for r in train} & {PATIENT[r] for r in test}
    if shared:
        raise ValueError(f"patients in both train and test: {sorted(shared)}")


def _load_one(rec):
    return C.detected_beat_features(*load_record(rec))


def load(records):
    """Features of matched detected beats per record. Q beats are dropped: the task is N/S/V/F."""
    X, y, g, false_det, missed = [], [], [], 0, []
    per_record = Parallel(n_jobs=4)(delayed(_load_one)(rec) for rec in records)
    for rec, (Xr, yr, unmatched, miss) in zip(records, per_record, strict=True):
        keep = yr != "Q"
        X.append(Xr[keep][:, COLS])
        y.append(yr[keep])
        g += [rec] * keep.sum()
        false_det += unmatched
        missed += miss
    return np.vstack(X), np.concatenate(y), np.array(g), false_det, {c: missed.count(c) for c in LABELS}


def scores(cm):
    """Per-class sensitivity, PPV, F1 and the macro-F1 from a confusion matrix (rows = true)."""
    tp = np.diag(cm)
    se, ppv = tp / np.maximum(cm.sum(1), 1), tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return {"se": se, "ppv": ppv, "f1": f1, "macro_f1": float(f1.mean())}


def patient_bootstrap(y, pred, g, n=2000):
    """95 % interval of macro-F1 when whole test patients, not beats, are resampled."""
    cms = np.array([confusion_matrix(y[g == r], pred[g == r], labels=LABELS) for r in np.unique(g)])
    rng = np.random.default_rng(0)
    return np.percentile([scores(cms[rng.integers(len(cms), size=len(cms))].sum(0))["macro_f1"]
                          for _ in range(n)], [2.5, 97.5])


def plot_cm(cm, title, path):
    share = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, f"{share[i, j]:.0%}\n{cm[i, j]}", ha="center", va="center", fontsize=9,
                color="white" if share[i, j] > 0.5 else "black")
    ax.set(xticks=range(4), yticks=range(4), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_importance(model, path):
    imp = model.feature_importances_
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.barh(np.array(USED)[order], imp[order], height=0.7, color="#2a78d6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlabel="impurity importance (training set)", title="Random forest features")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(results, y1, g1, y2, g2, false_det, missed):
    support = {c: int((y2 == c).sum()) for c in LABELS}

    def top_f(y, g):
        recs, n = np.unique(g[y == "F"], return_counts=True)
        return f"{n.max()} of {n.sum()} from record {recs[n.argmax()]}"

    lr, rf, dummy = (results[n] for n in ("Logistic regression", "Random forest", "Majority class (always N)"))
    s, v, f = (LABELS.index(c) for c in "SVF")
    out = ["# Baseline experiment: logistic regression and random forest", "",
           "Generated by `uv run python -m ecg.experiment`; do not edit by hand. "
           "Not a medical device, public MIT-BIH data only.", "",
           "## Setup", "",
           f"* **Pipeline:** detected R peaks, beats cut from {C.WIN[0] * 1000:.0f} to +{C.WIN[1] * 1000:.0f} ms, "
           "label taken from the reference beat within ±150 ms.",
           f"* **Features ({len(USED)}):** RR before, RR after, mean of up to 10 preceding RR, a QRS width proxy, "
           f"{C.N_MORPH} waveform samples. They are normalised per record without labels, but over the whole record, "
           "so this is offline analysis, not real time.",
           f"* **Train:** {len(DS1_CLEAN)} records of DS1, {len(y1)} beats. **Test:** {len(DS2)} records of DS2, "
           f"{len(y2)} beats. No patient is in both.",
           "* **Record 201 is left out of training.** It comes from the same man as record 202 in DS2 "
           "([PhysioNet](https://physionet.org/content/mitdb/1.0.0/)), so the usual DS1/DS2 split leaks one patient.",
           "* **Settings** were fixed before the first run and not changed after seeing DS2. Both models use balanced "
           "class weights. CV is 5-fold GroupKFold on the training patients.", "",
           "## Results on DS2", "",
           "| Model | Macro-F1 (N/S/V/F) | 95 % interval over patients | CV macro-F1 (train) | Accuracy |",
           "|---|---|---|---|---|"]
    for name, m in results.items():
        out.append(f"| {name} | {m['macro_f1']:.3f} | {m['lo']:.3f}–{m['hi']:.3f} | {m['cv']['macro_f1']:.3f} "
                   f"| {np.trace(m['cm']) / m['cm'].sum():.3f} |")
    out += ["", "The interval resamples whole test patients (2000 bootstrap draws).", ""]
    for name, m in results.items():
        if m is dummy:
            continue
        out += [f"### {name}", "",
                "| Class | Beats | Sensitivity | Sensitivity incl. missed beats | PPV | F1 | CV F1 |",
                "|---|---|---|---|---|---|---|"]
        for i, c in enumerate(LABELS):
            out.append(f"| {c} | {support[c]} | {m['se'][i]:.3f} | {m['cm'][i, i] / (support[c] + missed[c]):.3f} "
                       f"| {m['ppv'][i]:.3f} | {m['f1'][i]:.3f} | {m['cv']['f1'][i]:.3f} |")
        out += ["", "Confusion matrix (rows = true, columns = predicted):", "",
                "| | " + " | ".join(LABELS) + " |", "|---" * 5 + "|"]
        out += [f"| **{c}** | " + " | ".join(map(str, m["cm"][i])) + " |" for i, c in enumerate(LABELS)]
        out += ["", f"![{name}](figures/cm_{m['slug']}.png)", ""]
    out += [f"Not in the tables: {false_det} false detections, and reference beats the detector missed ("
            + ", ".join(f"{c} {n}" for c, n in missed.items()) + "). Q beats are dropped from training and test.", "",
            "![Random forest feature importance](figures/rf_importance.png)", "",
            "## Conclusions", "",
            f"1. **Neither model is good enough to rely on.** Macro-F1 is {lr['macro_f1']:.3f} for logistic regression "
            f"and {rf['macro_f1']:.3f} for the forest, against {dummy['macro_f1']:.3f} for always answering N.",
            f"2. **There is no clear winner.** The intervals overlap ({lr['lo']:.3f}–{lr['hi']:.3f} and "
            f"{rf['lo']:.3f}–{rf['hi']:.3f}): {len(DS2)} patients are too few to separate the models.",
            f"3. **They fail differently.** Logistic regression finds S beats (sensitivity {lr['se'][s]:.3f}) at the "
            f"price of many false alarms (PPV {lr['ppv'][s]:.3f}). The forest almost never reports S "
            f"(sensitivity {rf['se'][s]:.3f}), but its V calls are reliable (PPV {rf['ppv'][v]:.3f}, "
            f"sensitivity {rf['se'][v]:.3f}).",
            f"4. **Accuracy misleads here.** Always answering N already gives "
            f"{dummy['cm'].trace() / dummy['cm'].sum():.3f}, and the forest has high accuracy while missing "
            "nearly all S beats.",
            f"5. **F is not solved, and this data cannot settle it.** F1 is {lr['f1'][f]:.3f} and {rf['f1'][f]:.3f}. "
            f"F beats come almost entirely from one patient per side: {top_f(y1, g1)} in training, "
            f"{top_f(y2, g2)} in test.",
            f"6. **The 201/202 leak changes little here.** With record 201 added back to training, macro-F1 is "
            f"{lr['leaky']:.3f} for logistic regression and {rf['leaky']:.3f} for the forest. "
            "It is still a leak, so the headline numbers exclude it.", "",
            "## Caveats", "",
            "* DS2 is not untouched: earlier models in this project were already scored on it.",
            "* The normalisation and the detector threshold were chosen earlier on all of DS1, record 201 included; "
            "the form of the threshold (90th percentile) on all 44 records.",
            "* One database, one lead (MLII), 1975–1979 recordings. This experiment has no external check.",
            "* Impurity importance describes the training set and spreads weight over correlated waveform samples.", ""]
    (REPORTS / "baseline.md").write_text("\n".join(out))


def main():
    check_no_leak(DS1_CLEAN, DS2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("baseline") is None:
        mlflow.create_experiment("baseline", artifact_location=(ROOT / "mlruns" / "artifacts").as_uri())
    mlflow.set_experiment("baseline")

    Xa, ya, ga, _, _ = load(DS1)
    clean = np.isin(ga, DS1_CLEAN)
    X1, y1, g1 = Xa[clean], ya[clean], ga[clean]
    X2, y2, g2, false_det, missed = load(DS2)

    results = {}
    for name, make in MODELS.items():
        slug = name.split(" (")[0].lower().replace(" ", "_")
        with mlflow.start_run(run_name=slug):
            cv = scores(confusion_matrix(
                y1, cross_val_predict(make(), X1, y1, groups=g1, cv=GroupKFold(5)), labels=LABELS))
            model = make().fit(X1, y1)
            pred = model.predict(X2)
            cm = confusion_matrix(y2, pred, labels=LABELS)
            m = scores(cm)
            lo, hi = patient_bootstrap(y2, pred, g2)
            leaky = scores(confusion_matrix(y2, make().fit(Xa, ya).predict(X2), labels=LABELS))["macro_f1"]
            results[name] = {**m, "cm": cm, "cv": cv, "lo": lo, "hi": hi, "leaky": leaky, "slug": slug}

            est = model[-1] if hasattr(model, "steps") else model
            mlflow.log_params({"model": type(est).__name__, **est.get_params(), "features": ",".join(USED),
                               "train_records": ",".join(map(str, DS1_CLEAN)),
                               "test_records": ",".join(map(str, DS2)),
                               "n_train": len(y1), "n_test": len(y2)})
            mlflow.log_metrics({"macro_f1": m["macro_f1"], "macro_f1_lo": lo, "macro_f1_hi": hi,
                                "cv_macro_f1": cv["macro_f1"], "macro_f1_with_201": leaky,
                                **{f"{k}_{c}": m[k][i] for k in ("se", "ppv", "f1") for i, c in enumerate(LABELS)}})
            path = FIGURES / f"cm_{slug}.png"
            plot_cm(cm, f"{name.split(' (')[0]}, DS2", path)
            mlflow.log_artifact(path)
            mlflow.log_dict({"labels": LABELS, "rows_true_cols_pred": cm.tolist()}, "confusion_matrix.json")
            if slug == "random_forest":
                plot_importance(model, FIGURES / "rf_importance.png")
                mlflow.log_artifact(FIGURES / "rf_importance.png")
        print(f"{name}: DS2 macro-F1={m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] "
              f"CV={cv['macro_f1']:.3f} with 201={leaky:.3f}")
    write_report(results, y1, g1, y2, g2, false_det, missed)


if __name__ == "__main__":
    main()
