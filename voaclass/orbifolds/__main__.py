"""python -m voaclass.orbifolds [index ...]: one line per candidate (all candidates of the kinds of this package by
default): the construction is built to 16 coefficients and compared with the candidate."""
import sys

from .. import data, identify
from . import KINDS, candidates


def main(argv):
    """Run `voaclass.identify.verify` for the candidate numbers in argv (all of this package when empty) and print one
    line each; the exit status is 0 exactly when every candidate is identified."""
    ok = True
    for index in ([int(a) for a in argv] or candidates()):
        e = identify.identification(index)
        if e is None or e["kind"] not in KINDS:
            print(f"candidate {index}: no specification of the kinds {', '.join(KINDS)}")
            ok = False
            continue
        res = identify.verify(index, 16)
        c = data.candidate(index)
        verdict = "identified" if res["identified"] else "NOT identified"
        ok = ok and res["identified"]
        print(f"candidate {index} ({c['atlas_id']}, c = {c['c']}): {verdict} on {res['coefficients']} coefficients, "
              f"{res['modules']} modules; {e['kind']}: {e['description']}; {res['seconds']} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
