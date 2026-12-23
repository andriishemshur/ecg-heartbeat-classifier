# One model, different evaluation protocols

Same features and same gradient boosting settings everywhere, at the reference R positions. Only the choice of training and test beats changes.

| Protocol | Test beats | Accuracy | Macro-F1 (N/S/V/F) | Macro-F1 (N/S/V) | N F1 | S F1 | V F1 | F F1 |
|---|---|---|---|---|---|---|---|---|
| Random split of beats (same patients on both sides) | 50323 | 0.983 | 0.893 | 0.943 | 0.992 | 0.881 | 0.957 | 0.744 |
| Random split of beats, scored on DS2 beats only | 24700 | 0.982 | 0.892 | 0.944 | 0.991 | 0.884 | 0.956 | 0.735 |
| DS1 → DS2 as published (one shared patient) | 49668 | 0.915 | 0.583 | 0.767 | 0.954 | 0.531 | 0.817 | 0.030 |
| DS1 without 201 → DS2 (no shared patients) | 49668 | 0.928 | 0.590 | 0.785 | 0.962 | 0.539 | 0.853 | 0.005 |
| DS1 without 201 → INCART (another database) | 175757 | 0.959 | 0.587 | 0.780 | 0.981 | 0.435 | 0.924 | 0.008 |
