"""python -m voaclass.commutants [--certify] [index ...]: one line per candidate (all candidates of the family by
default).  --certify also checks that the double commutant has the modular data conjugate to those of the candidate
(slow for candidate 364)."""
import sys

from . import candidates, certify, verify


def main(argv):
    """Run `verify` (and `certify` with --certify) for the candidate numbers in argv and print one line each."""
    with_cert = "--certify" in argv
    todo = [int(a) for a in argv if a != "--certify"] or candidates()
    bad = 0
    for index in todo:
        r = verify(index)
        verdict = {True: "identified", False: "NOT identified", None: "factor built"}[r["identified"]]
        bad += r["identified"] is False
        fixed = ""
        if r["fixed_points"]:
            fixed = "; fixed points " + ", ".join(f"h = {f['h']} ({f['rule']})" for f in r["fixed_points"])
        cert = ""
        if with_cert and r["kind"] != "product":
            c = certify(index)
            cert = "; partner " + {True: "certified", False: "NOT certified", None: "not covered"}[c["certified"]]
        what = " x ".join(r["blocks"])
        if r["group_order"] > 1:
            what = f"Ex({what}) ({r['group_order']} currents)"
        note = "; " + r["note"] if "note" in r else ""
        print(f"candidate {index} ({r['kind']}): {verdict} on {r['coefficients']} coefficients, {r['modules']} "
              f"modules; commutant in {r['host']} of {what}, depth {r['depth']}{fixed}{cert}{note}; "
              f"{r['seconds']} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
