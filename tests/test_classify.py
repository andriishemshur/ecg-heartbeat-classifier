import numpy as np

from ecg.classify import baseline_predict, beat_features, detected_beat_features, metrics
from tests.test_detect import FS, synthetic_ecg


def test_end_to_end_labels_detected_beats_from_reference():
    sig, r = synthetic_ecg()
    sym = np.array(["N"] * len(r))
    sym[20] = "V"
    X, y, unmatched, missed = detected_beat_features(sig, FS, r, sym)
    Xr, yr = beat_features(sig, FS, r, sym)
    assert unmatched == 0 and missed == []
    assert X.shape == Xr.shape and list(y) == list(yr)  # same beats, same labels as at the reference
    assert y.tolist().count("V") == 1


def test_metrics_and_baseline_shapes():
    sig, r = synthetic_ecg()
    X, y = beat_features(sig, FS, r, np.array(["N"] * len(r)))
    pred = baseline_predict(X)
    assert len(pred) == len(y)
    m = metrics(y, y)
    assert m["f1"][0] == 1.0 and m["cm"].shape == (5, 5)
