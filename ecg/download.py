"""`python -m ecg.download [name ...]`: fetch public PhysioNet databases into data/ (gitignored).

Names: mitdb (training and test, ~100 MB), incartdb (external test, ~800 MB), qtdb (detector check, ~90 MB),
svdb (extra training data, 52 MB). Default: mitdb and incartdb, enough for the main results.
"""
import argparse

import wfdb

from .data import ROOT

NAMES = ("mitdb", "incartdb", "qtdb", "svdb")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="name", help=", ".join(NAMES))
    names = parser.parse_args().names or ["mitdb", "incartdb"]
    if unknown := set(names) - set(NAMES):
        parser.error(f"unknown database: {', '.join(sorted(unknown))}")
    for name in names:
        wfdb.dl_database(name, str(ROOT / name))


if __name__ == "__main__":
    main()
