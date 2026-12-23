import numpy as np
import pytest

from ecg.hrv import freq_domain, nn_intervals, time_domain


def test_time_domain_known_values():
    d = time_domain([800, 900] * 50)
    assert d["hr_bpm"] == pytest.approx(60000 / 850)
    assert d["rmssd_ms"] == pytest.approx(100)
    assert d["pnn50_pct"] == pytest.approx(100)
    assert time_domain([1000] * 20)["sdnn_ms"] == 0


@pytest.mark.parametrize("f_mod,dominant", [(0.1, "lf"), (0.25, "hf")])
def test_freq_domain_puts_power_in_the_right_band(f_mod, dominant):
    t, rr = [0.0], []
    while t[-1] < 600:
        rr.append(1000 + 50 * np.sin(2 * np.pi * f_mod * t[-1]))
        t.append(t[-1] + rr[-1] / 1000)
    d, _ = freq_domain(np.array(t[1:]), np.array(rr))
    assert (d["lf_hf"] > 5) if dominant == "lf" else (d["lf_hf"] < 0.2)


def test_nn_intervals_drop_ectopic_neighbours_and_outliers():
    fs = 100
    samples = np.array([0, 80, 160, 200, 280, 360, 760])  # V at 200; 400-sample gap = 4000 ms
    symbols = np.array(["N", "N", "N", "V", "N", "N", "N"])
    _, rr = nn_intervals(samples, symbols, fs)
    assert rr.tolist() == [800, 800, 800]


def test_short_segments_skip_ectopic_windows():
    from ecg.hrv import short_segments

    fs = 100
    samples = np.arange(0, 100 * 60 * 11, 100)  # one beat per second, 11 minutes
    symbols = np.array(["N"] * len(samples))
    symbols[330:400:2] = "V"  # second window: 35 of 300 beats ectopic -> dropped
    segs = short_segments(samples, symbols, fs)
    assert len(segs) == 1
    t, rr = segs[0]
    assert t.max() < 300 and np.all(rr == 1000)
