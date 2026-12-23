"""MIT-BIH Arrhythmia Database: record lists, AAMI mapping, loading."""
import re
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent / "data"
DATA = ROOT / "mitdb"

ALL = [
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119,
    121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 217, 219,
    220, 221, 222, 223, 228, 230, 231, 232, 233, 234,
]
PACED = [102, 104, 107, 217]
RECORDS = [r for r in ALL if r not in PACED]  # 44

# de Chazal et al. 2004 inter-patient split
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

# Records 201 and 202 come from the same man, and the de Chazal split puts them on opposite sides.
# PhysioNet asks to keep them together (https://physionet.org/content/mitdb/1.0.0/), so the
# leak-free training set drops 201 and leaves DS2 as published.
PATIENT = {r: 201 if r == 202 else r for r in ALL}
DS1_CLEAN = [r for r in DS1 if PATIENT[r] not in {PATIENT[t] for t in DS2}]

AAMI = {}
# B (bundle branch block, unspecified) and n (supraventricular escape) do not occur in mitdb;
# they are mapped like the other block and escape beats (L, R, e, j) for the INCART check.
for cls, syms in {"N": "NLRejBn", "S": "AaJS", "V": "VE", "F": "F", "Q": "/fQ"}.items():
    for s in syms:
        AAMI[s] = cls
CLASSES = ["N", "S", "V", "F", "Q"]


def _read(path, stop=None):
    """(signals in mV, lead names, fs, annotation samples, annotation symbols) of one WFDB record."""
    if not Path(f"{path}.hea").exists():
        raise FileNotFoundError(f"{path}.hea not found, run `python -m ecg.download {Path(path).parent.name}`")
    rec = wfdb.read_record(path, layout="uniform", stop=stop)
    ann = wfdb.read_annotations(path, annotator="atr", stop=stop)
    names = [ch.name for ch in rec.metadata.signals]
    return rec.signals.values, names, rec.metadata.fs, np.asarray(ann.sample), np.asarray(ann.symbol)


def load_record(name, stop=None):
    """Return (MLII signal in mV, fs, annotation sample indices, annotation symbols)."""
    sig, names, fs, samples, symbols = _read(str(DATA / str(name)), stop)
    return sig[:, names.index("MLII")], fs, samples, symbols  # by name: record 114 has its leads swapped


def beats(samples, symbols):
    """Keep only beat annotations (the AAMI-mappable symbols)."""
    keep = np.array([s in AAMI for s in symbols], dtype=bool)
    return samples[keep], symbols[keep]


def vf_episodes(samples, symbols):
    """(start, end) sample pairs of ventricular flutter/fibrillation episodes, marked '[' ... ']'."""
    starts = samples[symbols == "["]
    ends = samples[symbols == "]"]
    return list(zip(starts, ends, strict=False))


def outside(x, episodes):
    """Keep the sample indices x that fall outside every (start, end) episode."""
    x = np.asarray(x)
    keep = np.ones(len(x), dtype=bool)
    for a, b in episodes:
        keep &= (x < a) | (x > b)
    return x[keep]


INCART = ROOT / "incartdb"
INCART_RECORDS = [f"I{i:02d}" for i in range(1, 76)]
FS = 360  # mitdb rate; INCART (257 Hz) is resampled to it so every window and filter means the same


def _load_resampled(path, channel):
    """(signal resampled to 360 Hz in mV, 360, annotation samples at 360 Hz, symbols) for a non-mitdb record."""
    raw, names, fs, samples, symbols = _read(path)
    sig = resample_poly(raw[:, names.index(channel) if isinstance(channel, str) else channel], FS, fs)
    return sig, FS, np.round(samples * FS / fs).astype(int), symbols


def load_incart(name):
    """INCART record, lead II, resampled from 257 to 360 Hz. External test set only: nothing is tuned on it.

    Download once with `uv run python -m ecg.download incartdb` (~800 MB).
    """
    return _load_resampled(str(INCART / name), "II")


QTDB = ROOT / "qtdb"


def qtdb_records():
    """QT database records with reference beat annotations (.atr), minus the 15 excerpts of mitdb records
    (sel100 ... sel233), which would not be independent of the development data."""
    return sorted(p.stem for p in QTDB.glob("*.atr") if not re.fullmatch(r"sel[12]\d\d", p.stem))


def load_qtdb(name):
    """QT database record, first channel (leads differ per record; the rule was fixed before looking at results),
    resampled from 250 to 360 Hz. Held-out set for the T-wave check, chosen after INCART.

    Download once with `uv run python -m ecg.download qtdb` (~90 MB).
    """
    return _load_resampled(str(QTDB / name), 0)


SVDB = ROOT / "svdb"


def svdb_records():
    return sorted(p.stem for p in SVDB.glob("*.atr"))


def load_svdb(name):
    """MIT-BIH Supraventricular Arrhythmia Database record, first channel (the headers only say ECG1/ECG2, the real
    lead is unknown), resampled from 128 to 360 Hz. Used as extra training patients.

    Download once with `uv run python -m ecg.download svdb` (52 MB).
    """
    return _load_resampled(str(SVDB / name), 0)
