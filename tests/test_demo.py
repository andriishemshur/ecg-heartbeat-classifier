import numpy as np

from ecg.demo import busiest_window


def test_busiest_window_finds_abnormal_beats_and_prefers_the_earliest():
    times = np.arange(0.0, 1800)
    abnormal = (times >= 700) & (times < 760)
    assert busiest_window(times, abnormal, 300, 1800) == 480  # first whole-minute start that covers 700-760 s
    assert busiest_window(times, abnormal & False, 300, 1800) == 0
