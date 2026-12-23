import pytest

from ecg.data import AAMI, DS1, DS2, PACED, RECORDS


def test_split_is_inter_patient_and_complete():
    assert len(DS1) == len(DS2) == 22
    assert not set(DS1) & set(DS2)
    assert sorted(DS1 + DS2) == RECORDS and not set(PACED) & set(RECORDS)


def test_aami_mapping():
    assert {s: AAMI[s] for s in "NLReAJSVEF/fQ"} == dict(
        N="N", L="N", R="N", e="N", A="S", J="S", S="S", V="V", E="V", F="F", **{"/": "Q"}, f="Q", Q="Q"
    )
    assert AAMI["B"] == AAMI["n"] == "N"  # INCART-only symbols
    assert "+" not in AAMI and "~" not in AAMI  # rhythm / noise annotations are not beats


@pytest.mark.network
def test_record_100_streams_from_physionet():
    import wfdb

    url = "https://physionet.org/files/mitdb/1.0.0/100"
    rec = wfdb.read_record(url, layout="uniform", stop=3600)
    ann = wfdb.read_annotations(url, annotator="atr", stop=3600)
    assert rec.metadata.fs == 360 and "MLII" in [ch.name for ch in rec.metadata.signals] and len(ann.sample) > 10


def test_vf_episodes_are_excluded():
    import numpy as np

    from ecg.data import outside, vf_episodes

    samples = np.array([10, 100, 150, 200, 300])
    symbols = np.array(["N", "[", "!", "]", "N"])
    ep = vf_episodes(samples, symbols)
    assert ep == [(100, 200)]
    assert outside(np.array([10, 120, 199, 250]), ep).tolist() == [10, 250]
