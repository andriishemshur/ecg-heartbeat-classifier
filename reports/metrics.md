# Beat classification metrics (DS2, inter-patient)

Trained on DS1 without record 201 (49016 beats, 21 records), tested on DS2 (49668 beats, 22 records). Record 201 is left out because it is the same man as record 202 in DS2.
Q is shown but left out of the headline macro-F1.

## At reference R positions

### Rule baseline

**Macro-F1 (N/S/V/F): 0.413**

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| N | 44218 | 0.977 | 0.924 | 0.949 |
| S | 1836 | 0.287 | 0.796 | 0.421 |
| V | 3219 | 0.306 | 0.261 | 0.282 |
| F | 388 | 0.000 | 0.000 | 0.000 |
| Q | 7 | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true, columns = predicted):

| | N | S | V | F | Q |
|---|---|---|---|---|---|
| **N** | 40842 | 1580 | 1796 | 0 | 0 |
| **S** | 365 | 1461 | 10 | 0 | 0 |
| **V** | 326 | 2053 | 840 | 0 | 0 |
| **F** | 287 | 3 | 98 | 0 | 0 |
| **Q** | 1 | 1 | 5 | 0 | 0 |

### HistGradientBoosting

**Macro-F1 (N/S/V/F): 0.590**

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| N | 44218 | 0.985 | 0.941 | 0.962 |
| S | 1836 | 0.422 | 0.743 | 0.539 |
| V | 3219 | 0.754 | 0.982 | 0.853 |
| F | 388 | 0.059 | 0.003 | 0.005 |
| Q | 7 | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true, columns = predicted):

| | N | S | V | F | Q |
|---|---|---|---|---|---|
| **N** | 41590 | 1836 | 771 | 14 | 7 |
| **S** | 307 | 1364 | 165 | 0 | 0 |
| **V** | 29 | 28 | 3160 | 2 | 0 |
| **F** | 295 | 1 | 91 | 1 | 0 |
| **Q** | 5 | 0 | 2 | 0 | 0 |

## End to end (detected beats)

The detector runs on every record; each detection is labelled by the reference beat it matches within ±150 ms. The model is retrained on DS1 detections and tested on 49524 matched DS2 detections.
Not in the table: 87 DS2 detections with no reference beat (false positives), and these reference beats the detector missed: N 82, S 15, V 39, F 7, Q 1.

### HistGradientBoosting, detected beats

**Macro-F1 (N/S/V/F): 0.556**

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| N | 44136 | 0.990 | 0.888 | 0.936 |
| S | 1821 | 0.301 | 0.867 | 0.447 |
| V | 3180 | 0.735 | 0.970 | 0.836 |
| F | 381 | 0.005 | 0.005 | 0.005 |
| Q | 6 | 0.036 | 0.167 | 0.059 |

Confusion matrix (rows = true, columns = predicted):

| | N | S | V | F | Q |
|---|---|---|---|---|---|
| **N** | 39206 | 3624 | 858 | 426 | 22 |
| **S** | 70 | 1579 | 169 | 2 | 1 |
| **V** | 45 | 45 | 3084 | 6 | 0 |
| **F** | 292 | 2 | 81 | 2 | 4 |
| **Q** | 2 | 1 | 2 | 0 | 1 |
