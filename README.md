# Heartbeat classification that is tested on new patients

[![tests](https://github.com/andriishemshur/ecg-heartbeat-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/andriishemshur/ecg-heartbeat-classifier/actions/workflows/tests.yml)

Classifies ECG beats as **normal (N)**, **supraventricular ectopic (S)** or **ventricular ectopic (V)**, following the AAMI classes.
The model is trained on one group of patients and tested on others, then on a second database. Beats it is unsure about go to a human.

**This is a learning project. It is not a medical device and must not be used for diagnosis.**

## Results

| Test set | Beats | Macro-F1 (N/S/V) | N F1 | S F1 | V F1 |
|---|---|---|---|---|---|
| MIT-BIH, test patients (DS2, 22 records) | 49,668 | **0.785** | 0.962 | 0.539 | 0.853 |
| INCART, external database (75 records) | 175,757 | **0.780** | 0.981 | 0.435 | 0.924 |

The model also has a class for fusion beats (F), which it does not detect (F1 below 0.01). Averaged over all four classes,
macro-F1 is **0.590** on MIT-BIH and **0.587** on INCART. F beats are not removed from the test: they count as errors when the model calls them N, S or V.

**Referring uncertain beats.** With a confidence threshold set on training patients only, 8.1 % of the MIT-BIH test beats go to a human.
The error rate on the rest falls from 7.2 % to 4.0 %. On INCART 6.2 % are referred and it falls from 4.1 % to 1.8 %.

![Calibration, and error rate against the share of beats referred](reports/figures/reliability.png)

**The way of testing changes the score more than anything else here.** If beats are split at random, so that the same patients are in training and test,
the same model reaches 98.3 % accuracy and a four-class macro-F1 of 0.893 instead of 0.590.

![The same model under four evaluation protocols](reports/figures/protocols.png)

## Data

Only public [PhysioNet](https://physionet.org) databases, downloaded into `data/`, which is not in this repository.

| Database | Used for | Size |
|---|---|---|
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) | training and test | ~100 MB |
| [St Petersburg INCART](https://physionet.org/content/incartdb/1.0.0/) | external test | ~800 MB |
| [QT Database](https://physionet.org/content/qtdb/1.0.0/), [MIT-BIH Supraventricular](https://physionet.org/content/svdb/1.0.0/) | optional side experiments | ~90 MB, 52 MB |

## Split by patient

The split follows de Chazal et al. (2004): train on the DS1 records, test on the DS2 records. The published split has one leak:
records 201 (DS1) and 202 (DS2) come from the same man. Record 201 is therefore left out of training, which leaves 21 training records.
A test in `tests/` fails if a patient ever appears on both sides.

## Model

Gradient boosting (`HistGradientBoostingClassifier`, default settings, balanced class weights) on 31 features per beat: RR intervals and their ratios,
a QRS width proxy and 20 samples of the waveform. Features are normalised per record without using labels. The features were chosen by cross-validation
on DS1. The results above use the reference R positions. With the project's own R-peak detector in front (sensitivity 0.9971, PPV 0.9982
on DS2), the four-class macro-F1 is 0.556.

## Run it

Needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12 if necessary.

```bash
uv sync
uv run pytest                                 # synthetic signals, no download
uv run python -m ecg.download                 # MIT-BIH and INCART into data/
uv run python -m ecg.report                   # main results, about a minute
uv run python -m ecg.reliability              # referral and calibration, about a minute
uv run python -m ecg.demo                     # optional: interactive page, demo/index.html
```

The demo page ([screenshot](reports/figures/demo.jpg)) contains ECG excerpts, so it is built locally and not published here.

## Limitations

* **Few patients behind the rare classes.** 75 % of the S beats in DS2 come from one record, and 93 % of the F beats from another.
* **S is unreliable.** Precision is 0.42 on DS2 and 0.29 on INCART, so most S calls are false alarms.
* **Unstable.** Leaving out a single training record moves the four-class macro-F1 on DS2 between 0.560 and 0.642.
* **Referral is not a safety net.** 11 % of the S beats in DS2 are wrong without being flagged, and the model is overconfident on new patients.
* **Test sets are not untouched.** DS2 and INCART were scored repeatedly during development. The classifier was not tuned on them, but two
  detector choices saw them: the form of its threshold was picked on all 44 MIT-BIH records, and its T-wave check was added after errors on INCART.
  An experiment with more training data was also left out of the main model after its test scores were known ([details](METHODS.md#would-more-training-patients-help)).
* **Offline only.** Normalisation uses the whole recording, and one lead (MLII or lead II) is assumed.

## More

* [`METHODS.md`](METHODS.md): detector, HRV, side experiments and references
* [`MODEL_CARD.md`](MODEL_CARD.md): intended use and limits on one page
* [`reports/`](reports): generated tables. Each names the command that rebuilds it.

## License

Code: [MIT](LICENSE). The PhysioNet databases are not included and have their own license (ODC-By 1.0); references are in [`METHODS.md`](METHODS.md#data-and-references).
