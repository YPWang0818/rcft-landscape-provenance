"""python -m voaclass.gluing [index ...]: one line per candidate (all candidates of CASES and the vector of DROPPED by default)."""
import sys

from . import CASES, DROPPED, verify


def main(argv):
    """Run `verify` for the candidate numbers in argv (all of CASES and DROPPED when empty) and print one line each."""
    for index in ([int(a) if a.isdigit() else a for a in argv] or sorted(CASES) + sorted(DROPPED)):
        res = verify(index)
        d = res["details"]
        outcomes = ", ".join(f"{n} {k}" for k, n in sorted(d["outcomes"].items()))
        if CASES.get(index, {}).get("control"):
            verdict = "reproduced (positive control)" if d["reproduced"] else "NOT reproduced (positive control)"
        else:
            verdict = "excluded" if res["excluded"] else "NOT excluded"
        print(f"candidate {index} ({d['atlas_id']}, c = {d['c']}): {verdict}; partner "
              f"Ex({' x '.join(d['partner']['blocks'])}) {'certified' if d['partner']['certified'] else 'NOT certified'}; "
              f"hosts {' and '.join(d['hosts'])}; {d['n_embeddings']} Cartan data: {outcomes}; {res['seconds']} s")


if __name__ == "__main__":
    main(sys.argv[1:])
