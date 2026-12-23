import numpy as np
import pytest

from ecg.classify import WIN, cut_beats
from ecg.data import DS1, DS1_CLEAN, DS2, PATIENT
from ecg.experiment import check_no_leak, scores


def test_cut_beats_aligns_windows_and_drops_incomplete_ones():
    fs = 360
    sig = np.arange(3000.0)  # value == sample index, so any misalignment shows
    pos = [20, 50, 500, 900, 2900, 2950]  # 50 and 2900 have neighbours but no full window
    windows, kept = cut_beats(sig, fs, pos)
    before, after = int(-WIN[0] * fs), int(WIN[1] * fs)
    assert kept.tolist() == [2, 3]
    assert windows.shape == (2, before + after + 1)
    assert windows[:, before].tolist() == [500, 900]
    assert windows[0, 0] == 500 - before and windows[0, -1] == 500 + after


def test_no_patient_in_both_train_and_test():
    assert not {PATIENT[r] for r in DS1_CLEAN} & {PATIENT[r] for r in DS2}
    assert set(DS1) - set(DS1_CLEAN) == {201}  # same man as record 202 in DS2
    check_no_leak(DS1_CLEAN, DS2)


def test_leak_check_catches_the_published_split():
    with pytest.raises(ValueError, match="201"):
        check_no_leak(DS1, DS2)


def test_scores():
    m = scores(np.array([[8, 2], [0, 0]]))
    assert m["se"].tolist() == [0.8, 0.0] and m["ppv"].tolist() == [1.0, 0.0]
    assert m["macro_f1"] == pytest.approx(8 / 18)
