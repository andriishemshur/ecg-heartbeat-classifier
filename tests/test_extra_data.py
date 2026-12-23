import numpy as np
import pytest

from ecg.classify import metrics
from ecg.extra_data import macro, paired_interval


def test_macro_matches_headline_metric_and_interval_has_the_right_sign():
    rng = np.random.default_rng(0)
    y = rng.choice(list("NSVFQ"), 600)
    bad = np.where(rng.random(600) < 0.4, "N", y)
    m = metrics(y, bad)
    assert macro(m["cm"]) == pytest.approx(m["macro_f1_nsvf"])
    test = (None, y, np.repeat(np.arange(6), 100))
    lo, hi = paired_interval(test, bad, y, n=200)
    assert 0 < lo <= hi
    assert paired_interval(test, y, y, n=50).tolist() == [0, 0]
