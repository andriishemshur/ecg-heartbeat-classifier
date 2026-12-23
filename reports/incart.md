# External check: St Petersburg INCART 12-lead Arrhythmia Database

75 records of 30 min from 32 patients, lead II resampled from 257 to 360 Hz. Detector settings and the gradient boosting model (trained on mitdb DS1) are used unchanged.

## R-peak detection

| TP | FP | FN | Sensitivity | PPV |
|---|---|---|---|---|
| 174556 | 4821 | 1351 | 0.9923 | 0.9731 |

False positives are concentrated: the 8 worst records (I03, I05, I04, I40, I01, I54, I09, I10) hold 4531 of 4821. Per record: `incart_detection.csv`.

## Beat classification at reference R positions (175757 beats)

### Rule baseline

**Macro-F1 (N/S/V/F): 0.377**

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| N | 153574 | 0.985 | 0.899 | 0.940 |
| S | 1958 | 0.123 | 0.918 | 0.216 |
| V | 20000 | 0.343 | 0.360 | 0.351 |
| F | 219 | 0.000 | 0.000 | 0.000 |
| Q | 6 | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true, columns = predicted):

| | N | S | V | F | Q |
|---|---|---|---|---|---|
| **N** | 137990 | 1959 | 13625 | 0 | 0 |
| **S** | 68 | 1798 | 92 | 0 | 0 |
| **V** | 1893 | 10913 | 7194 | 0 | 0 |
| **F** | 146 | 7 | 66 | 0 | 0 |
| **Q** | 4 | 0 | 2 | 0 | 0 |

### HistGradientBoosting (trained on mitdb DS1)

**Macro-F1 (N/S/V/F): 0.587**

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| N | 153574 | 0.996 | 0.966 | 0.981 |
| S | 1958 | 0.292 | 0.853 | 0.435 |
| V | 20000 | 0.917 | 0.932 | 0.924 |
| F | 219 | 0.005 | 0.018 | 0.008 |
| Q | 6 | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true, columns = predicted):

| | N | S | V | F | Q |
|---|---|---|---|---|---|
| **N** | 148288 | 3118 | 1339 | 804 | 25 |
| **S** | 58 | 1671 | 229 | 0 | 0 |
| **V** | 408 | 930 | 18645 | 17 | 0 |
| **F** | 79 | 12 | 124 | 4 | 0 |
| **Q** | 3 | 0 | 3 | 0 | 0 |
