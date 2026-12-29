"""python -m voaclass.residue [--redundant] [--levels N] [index ...]: the commutant residue test, one line per candidate."""
import argparse

from . import CANDIDATES, summary, verify


def main():
    ap = argparse.ArgumentParser(description="The commutant residue test (default: every candidate it excludes).")
    ap.add_argument("index", nargs="*", type=int, help=f"candidate numbers (default: {CANDIDATES})")
    ap.add_argument("--levels", type=int, default=10, help="coefficients per component of the continuations")
    ap.add_argument("--redundant", action="store_true", help="also test the subalgebras that do not enter the verdict")
    a = ap.parse_args()
    for index in a.index or CANDIDATES:
        print(summary(verify(index, levels=a.levels, redundant=a.redundant)), flush=True)


if __name__ == "__main__":
    main()
