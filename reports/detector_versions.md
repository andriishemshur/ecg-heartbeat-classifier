# Detector v1 (no T-wave check) vs v2 (T-wave check)

v2 adds the Pan–Tompkins T-wave slope check with its published parameters (360 ms, half slope).
It was switched on after the INCART check showed T-wave false positives, so INCART is no longer a clean
test for this choice; the QT database (non-mitdb records, first channel) is the held-out set. k = 0.3 was
re-chosen on DS1 with the check on and came out unchanged.

| set | version | TP | FP | FN | Se | PPV |
|---|---|---|---|---|---|---|
| mitdb DS1 (tuning) | v1 | 50819 | 279 | 202 | 0.9960 | 0.9945 |
| mitdb DS1 (tuning) | v2 | 50812 | 265 | 209 | 0.9959 | 0.9948 |
| mitdb DS2 | v1 | 49574 | 124 | 138 | 0.9972 | 0.9975 |
| mitdb DS2 | v2 | 49568 | 87 | 144 | 0.9971 | 0.9982 |
| INCART (seen before the choice) | v1 | 174577 | 6493 | 1330 | 0.9924 | 0.9641 |
| INCART (seen before the choice) | v2 | 174556 | 4821 | 1351 | 0.9923 | 0.9731 |
| QT database, 67 records (held out) | v1 | 70624 | 1264 | 18 | 0.9997 | 0.9824 |
| QT database, 67 records (held out) | v2 | 70624 | 849 | 18 | 0.9997 | 0.9881 |
