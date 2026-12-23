# Model card: heartbeat classifier

**Not a medical device.** A portfolio and learning project. It must not be used for diagnosis, monitoring or treatment.

## Model
* `HistGradientBoostingClassifier` (scikit-learn, default settings, balanced class weights) on 31 features: RR intervals, a QRS width proxy
  and 20 waveform samples. Code: `ecg/classify.py`.
* **Input:** one ECG lead at 360 Hz with known R positions, whole recording available. **Output:** AAMI class N, S, V, F or Q per beat.
* No trained model file is shipped; `uv run python -m ecg.report` trains it from public data.

## Intended use
* Showing how evaluation choices change reported performance, and as a baseline for experiments on public data.
* **Out of scope:** any clinical use, real-time use, other leads or wearables without new validation, paced rhythms (excluded from the data).

## Data
* **Training:** MIT-BIH Arrhythmia Database, 21 records (DS1 without record 201, the same man as test record 202).
* **Test:** DS2, 22 records. **External test:** INCART, 75 records from 32 patients.
* Only public PhysioNet data. MIT-BIH recordings date from 1975–1979; performance by age or sex was not analysed.

## Performance (reference R positions)
| Test | Macro-F1 (N/S/V/F) | Macro-F1 (N/S/V) | S F1 | V F1 | F F1 |
|---|---|---|---|---|---|
| DS2 | 0.590 | 0.785 | 0.539 | 0.853 | 0.005 |
| INCART | 0.587 | 0.780 | 0.435 | 0.924 | 0.008 |

On beats found by the project's own detector, DS2 macro-F1 (N/S/V/F) is 0.556. Sources: [`reports/protocols.md`](reports/protocols.md), [`reports/metrics.md`](reports/metrics.md).

## Known limits
* **F beats are not detected.** Almost all training and test examples come from one patient each.
* **S is unreliable:** many false alarms, and 75 % of the S beats in DS2 come from one record.
* **Overconfident on new patients,** and temperature scaling does not fix it. Referring the 8 % least confident DS2 beats to a human catches 48 %
  of the errors; the rest go unnoticed ([`reports/reliability.md`](reports/reliability.md)).
* **Sensitive to the training patients:** dropping one record moves DS2 macro-F1 between 0.560 and 0.642 ([`reports/stability.md`](reports/stability.md)).
* DS2 and INCART have been scored repeatedly during development, so neither is an untouched test set any more.
