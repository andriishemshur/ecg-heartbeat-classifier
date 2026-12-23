# Methods and side experiments

Details behind the [README](README.md). The numbers come from the reports named in each section.

## Records

![Record 100](reports/figures/record100.png)

The analysis uses 44 records. The four paced records (102, 104, 107, 217) are left out, following AAMI practice. The lead is
chosen **by name** (`MLII`) because record 114 has its channels swapped.

## R-peak detection

The pipeline: 5–15 Hz Butterworth band-pass, then derivative, squaring and a 150 ms moving integration. Peaks come from `scipy.signal.find_peaks`
with a 200 ms refractory period and a threshold of k × the 90th percentile in each 10 s window. As in Pan–Tompkins, a **search-back** step
looks again inside any RR gap longer than 1.66 × the mean of the last 8 RR intervals, at half the threshold. A **T-wave check**,
also from Pan–Tompkins with its published parameters, drops a peak that comes less than 360 ms after the previous beat
if its steepest slope is under half of that beat's slope (see [the detector history](#detector-history-and-the-qt-database-check) for why it was added late).
Each peak is then moved to the R wave. A detection is correct if it falls within ±150 ms of a reference beat, using one-to-one matching.
Ventricular flutter/fibrillation episodes (between `[` and `]` annotations, only in record 207) are left out of scoring, as ANSI/AAMI EC57 does:
flutter waves are not annotated as beats, so without this every detector "fails" there (record 207 drops from 408 false positives to 2).

**The threshold was chosen on DS1 only.** I compared k = 0.2–0.4, with and without search-back, on the 22 DS1 records and kept the setting
with the fewest FP + FN (k = 0.3 with search-back; re-checked with the T-wave check on, still 0.3). DS2 was not looked at while choosing,
so its row is a held-out result.
One caveat: the percentile itself (90th) comes from an earlier version that compared four thresholds on all 44 records, DS2 included.
So DS2 is held out for k and search-back, but not entirely for the threshold's form.

| | TP | FP | FN | Sensitivity | PPV |
|---|---|---|---|---|---|
| DS1 (used for tuning) | 50812 | 265 | 209 | 0.9959 | 0.9948 |
| **DS2 (held out)** | 49568 | 87 | 144 | **0.9971** | **0.9982** |
| All 44 records | 100380 | 352 | 353 | 0.9965 | 0.9965 |

Per-record results are in [`reports/detection.csv`](reports/detection.csv). The weakest record is 108 (PPV 0.88), which is very noisy.
Records 203 and 228 have Se 0.97.

## HRV

HRV uses normal-to-normal (N–N) intervals only: both beats must be AAMI class N, and the interval must be 300–2000 ms.
For LF (0.04–0.15 Hz) and HF (0.15–0.4 Hz), the band edges of the Task Force (1996) guidelines, the NN series is cubically resampled
at 4 Hz (a common choice in HRV software, not one the guidelines prescribe) and passed to Welch's method.

Two tables:

* [`reports/hrv.csv`](reports/hrv.csv): the whole 30-minute record.
* [`reports/hrv_5min.csv`](reports/hrv_5min.csv): closer to the guidelines, which define frequency-domain HRV on short stationary recordings.
  Each record is cut into 5-minute windows; a window is kept if at least 90 % of its beats are N and its NN intervals cover at least 80 % of it.
  The table gives the median over kept windows. 179 windows qualify in 36 of 44 records; 8 records (119, 200, 203, 208, 213, 214, 232, 233)
  have too many ectopic beats for any window.

Record 100: HR 75.5 bpm, SDNN 36.0 ms, RMSSD 27.8 ms, pNN50 6.0 %, LF/HF 0.10 over the whole record; the 5-minute medians are
HR 75.3 bpm, SDNN 30.5 ms, RMSSD 28.0 ms, LF/HF 0.10. SDNN is lower in short windows, as expected: it grows with recording length.

![HRV record 100](reports/figures/hrv100.png)

## Beat classification (inter-patient)

**Why inter-patient?** A random beat-level split puts beats from the same patient in both training and test sets. Beats from one person look
very much alike, so the test rewards recognising patients. Measured here with the same model and a training set of about the same size:
98.3 % accuracy and macro-F1 0.893, with F1 0.881 on S and 0.744 on F. Scored on the DS2 beats alone, the random split still gives 0.892, so the
gap does not come from easier test records. A score like that says nothing about a new patient. So I use the standard de Chazal et al. (2004) split, train on DS1 and
test on DS2 (22 records each), with one correction. Nothing was tuned on DS2.

**One correction:** records 201 (DS1) and 202 (DS2) come from the same man, and [PhysioNet](https://physionet.org/content/mitdb/1.0.0/)
asks to keep them on the same side. The published split does not, so record 201 is left out of
training (21 records) and DS2 stays as published. I noticed this late: earlier versions of this project trained on 201 as well and reported
0.583 at the reference positions and 0.606 end to end.

The classifier works on the reference R positions. This keeps classification errors separate from detection errors.

* **Rule baseline:** QRS width proxy > 120 ms → V; else pre-RR < 0.85 × local mean RR → S; else N.
* **ML:** `HistGradientBoostingClassifier(class_weight="balanced")` with default settings. The features are pre-RR, post-RR, local and record-mean RR,
  RR ratios, the rhythm of the following beats (next RR and the mean of the next 10, relative to the local mean), the QRS width proxy, and
  20 morphology samples from −250 to +400 ms. Features are normalised per record (RR divided by the record's mean RR;
  morphology minus the record's median beat). This uses no labels. Per-record normalisation and the
  following-rhythm features were chosen with 5-fold GroupKFold on DS1.

DS2 results at the reference R positions (49 668 beats). Full tables are in [`reports/metrics.md`](reports/metrics.md):

| | Macro-F1 (N/S/V/F) | N F1 | S F1 | V F1 | F F1 |
|---|---|---|---|---|---|
| Rule baseline | 0.413 | 0.949 | 0.421 | 0.282 | 0.000 |
| Gradient boosting | **0.590** | 0.962 | 0.539 | 0.853 | 0.005 |
| Gradient boosting, end to end | **0.556** | 0.936 | 0.447 | 0.836 | 0.005 |

**End to end** means the detector runs first and the classifier sees only detected beats: each detection takes the label of the
reference beat it matches within ±150 ms, and the model is retrained on DS1 detections. The table covers the 49 524 matched DS2 beats;
the 87 false detections and 144 missed beats (N 82, S 15, V 39, F 7, Q 1) are listed in `reports/metrics.md`, not hidden.

![Baseline](reports/figures/confusion_baseline.png) ![ML](reports/figures/confusion_ml.png)

Reading the results: V beats are found well (recall 0.98, precision 0.75 at the reference positions). S recall is 0.74, but precision is low (0.42),
because many N beats in DS2 are called S. F (fusion) beats are essentially not detected, which is typical for inter-patient studies. The headline
macro-F1 leaves out Q, because DS2 has only 7 Q beats. These numbers are far below what the random split gives.
That gap is the point of splitting by patient.

**How stable is this?** Not very. Dropping any single training record other than 201 moves macro-F1 between 0.560 and 0.642 at the reference
positions and between 0.554 and 0.628 end to end ([`reports/stability.md`](reports/stability.md)). So the fall from 0.606 to 0.556 is inside the ordinary
spread, though at its low end, and cannot be put down to the leak alone. The leak does show on record 202 itself: without 201 in training,
N and S F1 there are the lowest of all the single-record drops, in both settings. Differences of a few hundredths between models in this project should not be read as real.

## Baseline experiment: logistic regression and random forest

`uv run python -m ecg.experiment` (about a minute) trains two simple models on detected beats, with RR and basic morphology features and no patient shared
between training and test. Results, per-patient intervals and conclusions are in [`reports/baseline.md`](reports/baseline.md).
Parameters, metrics and figures go to a local MLflow store in `mlruns/` (gitignored):

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Does the model know when it is wrong?

![Calibration and referral](reports/figures/reliability.png)

`uv run python -m ecg.reliability` (about a minute) sets a confidence threshold on held-out DS1 patients and refers less certain beats to a human:

| | Referred | Wrong, all beats | Wrong, not referred | Errors caught |
|---|---|---|---|---|
| DS2 | 8.1 % | 7.2 % | 4.0 % | 48 % |
| INCART | 6.2 % | 4.1 % | 1.8 % | 58 % |

It is no safety net: 11 % of the S beats and 68 % of the F beats in DS2 are wrong without being flagged, and the model stays overconfident on new patients
even after temperature scaling. The per-record table also shows how narrow the evidence is: 75 % of the S beats in DS2 come from record 232, 93 % of the
F beats from record 213, and 53 % of the false S alarms from records 202 and 219. Normalising from past beats only, as a near-online system would have to,
makes no measurable difference. Details: [`reports/reliability.md`](reports/reliability.md).

## Would more training patients help?

`uv run python -m ecg.extra_data` (a few minutes) adds the 78 records of the MIT-BIH Supraventricular Arrhythmia Database to training.
The result becomes much more stable: when training patients are resampled, the spread of macro-F1 on DS2 falls from 0.031 to 0.008 (SD, reference positions).
It does not become better: macro-F1 goes from 0.590 to 0.565 on DS2, within noise, and from 0.587 to 0.523 on INCART, a real loss from extra false S alarms.
Cross-validation on DS1 had predicted a gain (0.507 to 0.549). The main results therefore keep DS1-only training, a choice made after seeing these results.
Details: [`reports/extra_data.md`](reports/extra_data.md).

## External check: INCART

To see how much of this survives a new hospital, device and population, the same pipeline runs on the
[St Petersburg INCART 12-lead Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/) (75 records of 30 min, 32 patients),
using lead II resampled from 257 to 360 Hz. Nothing was tuned on INCART, with one exception explained in the next section:
it is where the T-wave false positives were found. The data is optional (about 800 MB); without it the report skips this step.
Full tables: [`reports/incart.md`](reports/incart.md).

| | mitdb DS2 | INCART |
|---|---|---|
| Detection sensitivity | 0.9971 | 0.9923 |
| Detection PPV | 0.9982 | **0.9731** |
| Macro-F1 (N/S/V/F), rule baseline | 0.413 | 0.377 |
| Macro-F1 (N/S/V/F), gradient boosting | 0.590 | 0.587 |
| V F1 / S F1 / F F1, gradient boosting | 0.853 / 0.539 / 0.005 | 0.924 / 0.435 / 0.008 |

![INCART](reports/figures/confusion_incart.png)

Reading it: the classifier transfers reasonably. V beats are found even better than on DS2, S recall stays high (0.85) but precision
drops to 0.29, and F stays unsolved. Detection PPV is the clear loss: 4 531 of the 4 821 false detections come from 8 records.

## Detector history and the QT database check

The first INCART run, without the T-wave check, gave PPV 0.9641. Most false peaks were in three records (I03, I04, I05) of one patient
with acute myocardial infarction and ST elevation, typically 280–500 ms after the R wave: tall T waves. The Pan–Tompkins T-wave check targets exactly
this. It had been tried on DS1 before and dropped, because it barely changed the error count there.

Switching it on after seeing INCART would quietly turn INCART into a tuning set. So the check went in with the published parameters
(nothing tuned), k was re-chosen on DS1 (unchanged), and the decision was tested on a database not used before: the
[QT Database](https://physionet.org/content/qtdb/1.0.0/), 15-minute records at 250 Hz from several other PhysioNet databases. I used the 67 records
that have reference beat annotations and are **not** excerpts of mitdb (the 15 `sel1xx`/`sel2xx` records are left out), the first channel of each
(the lead differs per record; this rule was fixed before looking at results), resampled to 360 Hz. Full table: [`reports/detector_versions.md`](reports/detector_versions.md).

| | v1, no T-wave check | v2, T-wave check |
|---|---|---|
| mitdb DS1 (tuning) | Se 0.9960, PPV 0.9945 | Se 0.9959, PPV 0.9948 |
| mitdb DS2 | Se 0.9972, PPV 0.9975 | Se 0.9971, PPV 0.9982 |
| INCART (where the problem was found) | Se 0.9924, PPV 0.9641 | Se 0.9923, PPV 0.9731 |
| **QT database (held out)** | Se 0.9997, PPV 0.9824 | **Se 0.9997, PPV 0.9881** |

On the held-out QT records the check removes a third of the false positives (1 264 → 849) and costs no sensitivity, so it stays.
What it does not fix: 826 of the remaining 849 come from two European ST-T records whose first channel is lead III. In sele0111 tall, steep
T waves 325 ms after the R wave pass the slope test; in sele0129 the heart rate is slow and the T wave arrives about 390 ms after the R wave,
outside the 360 ms window. Adapting the window to the heart rate would be the next idea, but it would need yet another held-out set to test honestly.

INCART annotations use two symbols mitdb lacks: `B` (bundle branch block, 1 beat) and `n` (supraventricular escape, 32 beats).
They are mapped to N, like the block and escape beats L, R, e and j. That mapping is my choice, not taken from the AAMI standard.

## Limits of the detector and HRV

* The detector uses a single adaptive threshold (plus search-back), not Pan–Tompkins' separate signal and noise levels. It loses precision on tall T waves.
* The end-to-end score covers matched detections only; false and missed detections are counted separately, not as classification errors.
* The QRS "width" is a band-passed energy proxy, not a measured clinical QRS duration.
* HRV comes from arrhythmia recordings of mostly older patients. Even the 5-minute windows are not the supine, resting,
  controlled-breathing recordings the guidelines assume.

## Data and references

* Laguna P, Mark RG, Goldberger A, Moody GB. *A database for evaluation of algorithms for measurement of QT and other waveform intervals in the ECG.* Computers in Cardiology 24:673–676 (1997).
* QT Database v1.0.0, https://doi.org/10.13026/C24K53, licensed under ODC-By 1.0.
* St Petersburg INCART 12-lead Arrhythmia Database v1.0.0, https://doi.org/10.13026/C2V88N, licensed under ODC-By 1.0.
* MIT-BIH Supraventricular Arrhythmia Database v1.0.0, https://doi.org/10.13026/C2V30W, licensed under ODC-By 1.0.
* Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng in Med and Biol 20(3):45–50 (2001).
* Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220 (2000).
* MIT-BIH Arrhythmia Database v1.0.0, https://doi.org/10.13026/C2F305, licensed under ODC-By 1.0.
* Pan J, Tompkins WJ. *A real-time QRS detection algorithm.* IEEE TBME 32(3):230–236 (1985).
* Task Force of the ESC and NASPE. *Heart rate variability: standards of measurement, physiological interpretation and clinical use.* Circulation 93(5):1043–1065 (1996).
* ANSI/AAMI EC57: *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.*
* de Chazal P, O'Dwyer M, Reilly RB. *Automatic classification of heartbeats using ECG morphology and heartbeat interval features.* IEEE TBME 51(7):1196–1206 (2004).
