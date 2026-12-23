"""`python -m ecg.report`: regenerate every number and figure in reports/."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from . import classify as C
from .data import (
    CLASSES,
    DS1,
    DS1_CLEAN,
    DS2,
    INCART,
    INCART_RECORDS,
    RECORDS,
    beats,
    load_incart,
    load_qtdb,
    load_record,
    outside,
    qtdb_records,
    vf_episodes,
)
from .detect import detect_r_peaks, match
from .hrv import freq_domain, nn_intervals, short_segments, time_domain

REPORTS = Path(__file__).resolve().parent.parent / "reports"
FIGURES = REPORTS / "figures"


def plot_record100():
    sig, fs, s, sym = load_record(100, stop=3600)
    t = np.arange(len(sig)) / fs
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t, sig, lw=0.8)
    for x, c in zip(s, sym, strict=True):
        ax.annotate(c, (x / fs, sig[x]), textcoords="offset points", xytext=(0, 6), ha="center", color="C3")
    ax.set(xlabel="time (s)", ylabel="MLII (mV)", title="MIT-BIH record 100, first 10 s, reference beat labels")
    fig.tight_layout()
    fig.savefig(FIGURES / "record100.png", dpi=120)
    plt.close(fig)


def detection():
    """Per-record Se/PPV; VF/flutter episodes excluded as in ANSI/AAMI EC57. Pooled rows for DS1, DS2, all."""
    rows, tot = [], {}
    for rec in RECORDS:
        sig, fs, s, sym = load_record(rec)
        ref, _ = beats(s, sym)
        ep = vf_episodes(s, sym)
        tp, fp, fn = match(outside(ref, ep), outside(detect_r_peaks(sig, fs), ep), fs)
        split = "DS1" if rec in DS1 else "DS2"
        for key in (split, "all"):
            tot[key] = tot.get(key, np.zeros(3, int)) + (tp, fp, fn)
        rows.append([rec, split, tp, fp, fn])
    for key in ("DS1", "DS2", "all"):
        rows.append([f"pooled {key}", key, *tot[key]])
    rows = [r + [r[2] / (r[2] + r[4]), r[2] / (r[2] + r[3])] for r in rows]
    with open(REPORTS / "detection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record", "split", "tp", "fp", "fn", "se", "ppv"])
        w.writerows([r[:5] + [f"{r[5]:.4f}", f"{r[6]:.4f}"] for r in rows])
    return rows


def hrv():
    keys = ["hr_bpm", "sdnn_ms", "rmssd_ms", "pnn50_pct", "lf_ms2", "hf_ms2", "lf_hf"]
    rows = []
    for rec in RECORDS:
        sig, fs, s, sym = load_record(rec)
        t, rr = nn_intervals(s, sym, fs)
        fd, (f, p) = freq_domain(t, rr)
        d = {**time_domain(rr), **fd}
        rows.append([rec, len(rr)] + [f"{d[k]:.2f}" for k in keys])
        if rec == 100:
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3))
            a1.plot(t / 60, rr, lw=0.6)
            a1.set(xlabel="time (min)", ylabel="NN (ms)", title="Record 100 NN tachogram")
            a2.semilogy(f, p)
            for lo, hi, c in [(0.04, 0.15, "C1"), (0.15, 0.4, "C2")]:
                a2.axvspan(lo, hi, color=c, alpha=0.2)
            a2.set(xlim=(0, 0.5), xlabel="Hz", ylabel="ms²/Hz", title="Welch PSD (LF orange, HF green)")
            fig.tight_layout()
            fig.savefig(FIGURES / "hrv100.png", dpi=120)
            plt.close(fig)
    with open(REPORTS / "hrv.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record", "n_nn"] + keys)
        w.writerows(rows)
    return rows


def hrv_short():
    """Task Force style: 5-min windows of mostly normal rhythm, median over windows per record."""
    keys = ["hr_bpm", "sdnn_ms", "rmssd_ms", "pnn50_pct", "lf_ms2", "hf_ms2", "lf_hf"]
    rows = []
    for rec in RECORDS:
        _, fs, s, sym = load_record(rec)
        segs = short_segments(s, sym, fs)
        vals = [{**time_domain(rr), **freq_domain(t, rr)[0]} for t, rr in segs]
        med = [f"{np.median([v[k] for v in vals]):.2f}" if vals else "" for k in keys]
        rows.append([rec, len(segs)] + med)
    with open(REPORTS / "hrv_5min.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record", "n_windows"] + [f"median_{k}" for k in keys])
        w.writerows(rows)
    return rows


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def md_block(name, m):
    lines = [f"### {name}", "", f"**Macro-F1 (N/S/V/F): {m['macro_f1_nsvf']:.3f}**", "",
             "| class | support | precision | recall | F1 |", "|---|---|---|---|---|"]
    for i, c in enumerate(CLASSES):
        lines.append(f"| {c} | {m['support'][i]} | {m['precision'][i]:.3f} | {m['recall'][i]:.3f} | {m['f1'][i]:.3f} |")
    lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
              "| | " + " | ".join(CLASSES) + " |", "|---" * 6 + "|"]
    for i, c in enumerate(CLASSES):
        lines.append(f"| **{c}** | " + " | ".join(str(v) for v in m["cm"][i]) + " |")
    return lines + [""]


def _without(rec, X1, y1, g1, X2, y2, g2):
    """[macro-F1 on DS2, macro-F1 on DS2 minus record 202, N/S/V F1 on record 202] with one DS1 record dropped."""
    pred = C.train_ml(X1[g1 != rec], y1[g1 != rec]).predict(X2)
    on202 = g2 == 202
    return [C.metrics(y2, pred)["macro_f1_nsvf"], C.metrics(y2[~on202], pred[~on202])["macro_f1_nsvf"],
            *C.metrics(y2[on202], pred[on202])["f1"][:3]]


def stability(ref, e2e):
    """How much gradient boosting on DS2 moves when any single training record is dropped. Description, not tuning."""
    out = ["# Stability: gradient boosting with one training record dropped", "",
           "Scores on DS2. Record 201 is the same man as record 202 in DS2; the other rows show how much the result",
           "moves for no such reason. Nothing is chosen from this table.", ""]
    ranges = []
    for name, data in (("At reference R positions", ref), ("End to end (detected beats)", e2e)):
        rows = Parallel(n_jobs=4)(delayed(_without)(r, *data) for r in [None] + DS1)
        other = [r[0] for rec, r in zip(DS1, rows[1:], strict=True) if rec != 201]
        ranges.append((min(other), float(np.median(other)), max(other)))
        out += [f"## {name}", "",
                f"Dropping any record other than 201: macro-F1 {ranges[-1][0]:.3f} to {ranges[-1][2]:.3f}, "
                f"median {ranges[-1][1]:.3f}.", "",
                "| dropped record | macro-F1 DS2 | the same without 202 | N F1 on 202 | S F1 on 202 | V F1 on 202 |",
                "|---|---|---|---|---|---|"]
        out += [f"| {rec or 'none'} | " + " | ".join(f"{v:.3f}" for v in r) + " |"
                for rec, r in zip([None] + DS1, rows, strict=True)]
        out.append("")
    (REPORTS / "stability.md").write_text("\n".join(out))
    return ranges


def random_split(X, y, g):
    """The common shortcut, for comparison only: beats of all 44 records shuffled and halved, so every patient is
    on both sides. Half and half keeps the training set about as large as DS1; only the way of splitting differs.
    Returns metrics on the test half and on its DS2 beats alone."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=0)
    pred = C.train_ml(X[train], y[train]).predict(X[test])
    ds2 = np.isin(g[test], DS2)
    return C.metrics(y[test], pred), C.metrics(y[test][ds2], pred[ds2])


def protocols(rows):
    """reports/protocols.md and .png: one model and feature set, scored under different evaluation protocols."""
    acc = [np.trace(m["cm"]) / m["cm"].sum() for _, _, m in rows]
    out = ["# One model, different evaluation protocols", "",
           "Same features and same gradient boosting settings everywhere, at the reference R positions. "
           "Only the choice of training and test beats changes.", "",
           "| Protocol | Test beats | Accuracy | Macro-F1 (N/S/V/F) | Macro-F1 (N/S/V) | N F1 | S F1 | V F1 | F F1 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for (name, _, m), a in zip(rows, acc, strict=True):
        out.append(f"| {name} | {m['cm'].sum()} | {a:.3f} | {m['macro_f1_nsvf']:.3f} | {m['macro_f1_nsv']:.3f} | "
                   + " | ".join(f"{v:.3f}" for v in m["f1"][:4]) + " |")
    (REPORTS / "protocols.md").write_text("\n".join(out) + "\n")

    shown = [(label, a, m["macro_f1_nsvf"]) for (_, label, m), a in zip(rows, acc, strict=True) if label]
    y = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k, (metric, color) in enumerate((("Accuracy", "#257de0"), ("Macro-F1 (N/S/V/F)", "#f47230"))):
        vals = [row[k + 1] for row in shown]
        bars = ax.barh(y + (k - 0.5) * 0.36, vals, height=0.32, color=color, label=metric)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9, color="#333333")
    ax.set(yticks=y, yticklabels=[row[0] for row in shown], xlim=(0, 1.08), xticks=np.arange(0, 1.01, 0.2),
           title="Same model, same features: the score depends on how you test")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "protocols.png", dpi=130)
    plt.close(fig)


def classification():
    Xa, ya, ga = C.dataset(DS1)
    X2, y2, g2 = C.dataset(DS2)
    X1, y1 = Xa[np.isin(ga, DS1_CLEAN)], ya[np.isin(ga, DS1_CLEAN)]
    base = C.metrics(y2, C.baseline_predict(X2))
    ml = C.metrics(y2, C.train_ml(X1, y1).predict(X2))
    plot_cm(base["cm"], "Rule baseline, DS2", FIGURES / "confusion_baseline.png")
    plot_cm(ml["cm"], "Gradient boosting, DS2", FIGURES / "confusion_ml.png")

    # end to end: detect, match to the reference, classify the detected beats
    Ea, ea, ha = C.dataset(DS1, end_to_end=True)
    E2, e2, h2 = C.dataset(DS2, end_to_end=True)
    E1, e1 = Ea[np.isin(ha, DS1_CLEAN)], ea[np.isin(ha, DS1_CLEAN)]
    e2e = C.metrics(e2, C.train_ml(E1, e1).predict(E2))
    unmatched, missed = 0, []
    for rec in DS2:
        _, _, n_un, miss = C.detected_beat_features(*load_record(rec))
        unmatched += n_un
        missed += miss
    missed_by_class = {c: missed.count(c) for c in CLASSES}

    out = ["# Beat classification metrics (DS2, inter-patient)", "",
           f"Trained on DS1 without record 201 ({len(y1)} beats, {len(DS1_CLEAN)} records), "
           f"tested on DS2 ({len(y2)} beats, {len(DS2)} records). "
           "Record 201 is left out because it is the same man as record 202 in DS2.",
           "Q is shown but left out of the headline macro-F1.", "",
           "## At reference R positions", ""]
    out += md_block("Rule baseline", base) + md_block("HistGradientBoosting", ml)
    out += ["## End to end (detected beats)", "",
            f"The detector runs on every record; each detection is labelled by the reference beat it matches within "
            f"±150 ms. The model is retrained on DS1 detections and tested on {len(e2)} matched DS2 detections.",
            f"Not in the table: {unmatched} DS2 detections with no reference beat (false positives), "
            "and these reference beats the detector missed: "
            + ", ".join(f"{c} {n}" for c, n in missed_by_class.items()) + ".", ""]
    out += md_block("HistGradientBoosting, detected beats", e2e)
    (REPORTS / "metrics.md").write_text("\n".join(out))
    rand, rand_ds2 = random_split(np.vstack([Xa, X2]), np.concatenate([ya, y2]), np.concatenate([ga, g2]))
    published = C.metrics(y2, C.train_ml(Xa, ya).predict(X2))
    rows = [("Random split of beats (same patients on both sides)",
             "Random split of beats\n(patients on both sides)", rand),
            ("Random split of beats, scored on DS2 beats only", None, rand_ds2),
            ("DS1 → DS2 as published (one shared patient)", "DS1 → DS2 as published\n(one shared patient)", published),
            ("DS1 without 201 → DS2 (no shared patients)", "DS1 without 201 → DS2\n(no shared patients)", ml)]
    return base, ml, e2e, rows, stability((Xa, ya, ga, X2, y2, g2), (Ea, ea, ha, E2, e2, h2))


def _score_one(loader, rec, kw):
    sig, fs, s, sym = loader(rec)
    ref, _ = beats(s, sym)
    ep = vf_episodes(s, sym)
    return [rec, *match(outside(ref, ep), outside(detect_r_peaks(sig, fs, **kw), ep), fs)]


def score(loader, records, **kw):
    """Pooled (tp, fp, fn) and per-record rows for one detector setting; VF episodes excluded."""
    rows = Parallel(n_jobs=4)(delayed(_score_one)(loader, rec, kw) for rec in records)
    return np.sum([r[1:] for r in rows], axis=0), rows


def detector_versions():
    """v1 (no T-wave check) against v2 (T-wave check) on every set; the QT database is held out for this choice."""
    sets = [("mitdb DS1 (tuning)", load_record, DS1), ("mitdb DS2", load_record, DS2)]
    if (INCART / "I75.dat").exists():
        sets.append(("INCART (seen before the choice)", load_incart, INCART_RECORDS))
    qt = qtdb_records()
    if qt:
        sets.append((f"QT database, {len(qt)} records (held out)", load_qtdb, qt))
    out = ["# Detector v1 (no T-wave check) vs v2 (T-wave check)", "",
           "v2 adds the Pan–Tompkins T-wave slope check with its published parameters (360 ms, half slope).",
           "It was switched on after the INCART check showed T-wave false positives, so INCART is no longer a clean",
           "test for this choice; the QT database (non-mitdb records, first channel) is the held-out set. k = 0.3 was",
           "re-chosen on DS1 with the check on and came out unchanged.", "",
           "| set | version | TP | FP | FN | Se | PPV |", "|---|---|---|---|---|---|---|"]
    result = {}
    for name, loader, recs in sets:
        for version, tw in (("v1", False), ("v2", True)):
            (tp, fp, fn), rows = score(loader, recs, twave=tw)
            out.append(f"| {name} | {version} | {tp} | {fp} | {fn} | {tp / (tp + fn):.4f} | {tp / (tp + fp):.4f} |")
            result[(name, version)] = (tp / (tp + fn), tp / (tp + fp))
            if loader is load_qtdb and tw:
                with open(REPORTS / "qtdb_detection.csv", "w", newline="") as f:
                    csv.writer(f).writerows([["record", "tp", "fp", "fn"], *rows])
    (REPORTS / "detector_versions.md").write_text("\n".join(out) + "\n")
    return result


def incart():
    """External check on INCART (other patients, country, device, lead II, 257 Hz).

    Detector and DS1-trained model exactly as chosen on mitdb DS1; nothing here is tuned.
    """
    if not (INCART / "I75.dat").exists():
        print("incart: skipped, run `python -m ecg.download incartdb` first")
        return None
    tot = np.zeros(3, int)
    Xs, ys, rows = [], [], []
    for rec in INCART_RECORDS:
        sig, fs, s, sym = load_incart(rec)
        ref, _ = beats(s, sym)
        ep = vf_episodes(s, sym)
        counts = match(outside(ref, ep), outside(detect_r_peaks(sig, fs), ep), fs)
        tot += counts
        rows.append([rec, *counts])
        X, y = C.beat_features(sig, fs, s, sym)
        Xs.append(X)
        ys.append(y)
    X2, y2 = np.vstack(Xs), np.concatenate(ys)
    X1, y1, _ = C.dataset(DS1_CLEAN)
    base = C.metrics(y2, C.baseline_predict(X2))
    ml = C.metrics(y2, C.train_ml(X1, y1).predict(X2))
    with open(REPORTS / "incart_detection.csv", "w", newline="") as f:
        csv.writer(f).writerows([["record", "tp", "fp", "fn"], *rows])
    worst = sorted(rows, key=lambda r: -r[2])[:8]
    tp, fp, fn = tot
    out = ["# External check: St Petersburg INCART 12-lead Arrhythmia Database", "",
           "75 records of 30 min from 32 patients, lead II resampled from 257 to 360 Hz. "
           "Detector settings and the gradient boosting model (trained on mitdb DS1) are used unchanged.", "",
           "## R-peak detection", "",
           "| TP | FP | FN | Sensitivity | PPV |", "|---|---|---|---|---|",
           f"| {tp} | {fp} | {fn} | {tp / (tp + fn):.4f} | {tp / (tp + fp):.4f} |", "",
           f"False positives are concentrated: the 8 worst records ({', '.join(r[0] for r in worst)}) hold "
           f"{sum(r[2] for r in worst)} of {fp}. Per record: `incart_detection.csv`.", "",
           f"## Beat classification at reference R positions ({len(y2)} beats)", ""]
    out += md_block("Rule baseline", base) + md_block("HistGradientBoosting (trained on mitdb DS1)", ml)
    (REPORTS / "incart.md").write_text("\n".join(out))
    plot_cm(ml["cm"], "Gradient boosting, INCART", FIGURES / "confusion_incart.png")
    return tp / (tp + fn), tp / (tp + fp), base, ml


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_record100()
    det = detection()
    for r in det[-3:]:
        print(f"detection {r[0]}: Se={r[5]:.4f} PPV={r[6]:.4f}")
    hrv()
    short = hrv_short()
    usable = [r for r in short if r[1]]
    print(f"hrv: reports/hrv.csv; 5-min windows: {sum(r[1] for r in short)} in {len(usable)} of {len(short)} records")
    base, ml, e2e, rows, ranges = classification()
    print(f"macro-F1 N/S/V/F on DS2: baseline={base['macro_f1_nsvf']:.3f} ml={ml['macro_f1_nsvf']:.3f} "
          f"end-to-end ml={e2e['macro_f1_nsvf']:.3f}")
    for name, (lo, med, hi) in zip(("reference", "end-to-end"), ranges, strict=True):
        print(f"ml with one other training record dropped, {name}: {lo:.3f}-{hi:.3f}, median {med:.3f}")
    for (name, version), (se, ppv) in detector_versions().items():
        print(f"detector {version} on {name}: Se={se:.4f} PPV={ppv:.4f}")
    ext = incart()
    if ext:
        se, ppv, b, m = ext
        rows.append(("DS1 without 201 → INCART (another database)", "DS1 without 201 → INCART\n(another database)", m))
        print(f"incart: detection Se={se:.4f} PPV={ppv:.4f}; macro-F1 baseline={b['macro_f1_nsvf']:.3f} "
              f"ml={m['macro_f1_nsvf']:.3f}")
    protocols(rows)
    for name, _, m in rows:
        print(f"protocol {name}: accuracy={np.trace(m['cm']) / m['cm'].sum():.3f} macro-F1 N/S/V/F="
              f"{m['macro_f1_nsvf']:.3f} N/S/V={m['macro_f1_nsv']:.3f}")


if __name__ == "__main__":
    main()
