import numpy as np

from ecg.detect import detect_r_peaks, match

FS = 360


def synthetic_ecg(n_beats=60, seed=0):
    """Gaussian 'QRS' spikes with jittered RR, a slow baseline wander and noise."""
    rng = np.random.default_rng(seed)
    rr = rng.uniform(0.6, 1.1, n_beats)
    r = (np.cumsum(rr) * FS).astype(int)
    t = np.arange(r[-1] + FS)
    sig = np.zeros(len(t))
    for p in r:
        sig += 1.2 * np.exp(-0.5 * ((t - p) / (0.010 * FS)) ** 2)  # ~25 ms wide R
        sig += 0.25 * np.exp(-0.5 * ((t - p - 0.25 * FS) / (0.04 * FS)) ** 2)  # T wave
    sig += 0.3 * np.sin(2 * np.pi * 0.3 * t / FS) + rng.normal(0, 0.03, len(t))
    return sig, r


def test_detector_finds_every_synthetic_beat():
    sig, r = synthetic_ecg()
    det = detect_r_peaks(sig, FS)
    tp, fp, fn = match(r, det, FS)
    assert (fp, fn) == (0, 0)
    assert np.max(np.abs(np.sort(det) - r)) <= 0.02 * FS  # located within 20 ms


def test_match_is_one_to_one_and_respects_tolerance():
    ref = np.array([100, 500, 900])
    assert match(ref, ref, FS) == (3, 0, 0)
    assert match(ref, np.array([101, 102, 900]), FS) == (2, 1, 1)  # two detections, one beat
    assert match(ref, ref + int(0.16 * FS), FS) == (0, 3, 3)  # outside +-150 ms
    assert match(ref, np.array([], int), FS) == (0, 0, 3)


def test_search_back_recovers_a_small_beat():
    sig, r = synthetic_ecg(seed=1)
    # the beat whose removal leaves the longest gap, so the gap clearly exceeds 1.66 x mean RR
    k = 11 + int(np.argmax(r[12:51] - r[10:49]))  # gap r[k+1] - r[k-1]
    t = np.arange(len(sig))
    # shrink that R wave to 40 % so it falls under the main threshold but not under half of it
    sig -= 0.6 * 1.2 * np.exp(-0.5 * ((t - r[k]) / (0.010 * FS)) ** 2)
    missed = detect_r_peaks(sig, FS, searchback=False)
    found = detect_r_peaks(sig, FS)
    assert match(r, missed, FS)[2] == 1
    assert match(r, found, FS) == (len(r), 0, 0)


def test_t_wave_check_drops_tall_t_waves():
    sig, r = synthetic_ecg(seed=2)
    t = np.arange(len(sig))
    # tall T waves 280 ms after every R: energetic enough to pass the main threshold, but less steep than the R wave.
    # (Much steeper T waves, 20 ms wide, still get through: the known limit seen in QT record sele0111.)
    for p in r:
        sig += 0.8 * np.exp(-0.5 * ((t - p - 0.28 * FS) / (0.03 * FS)) ** 2)
    assert match(r, detect_r_peaks(sig, FS, twave=False), FS)[1] > 10  # many T waves counted as beats
    assert match(r, detect_r_peaks(sig, FS), FS) == (len(r), 0, 0)
