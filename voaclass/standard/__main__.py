"""python -m voaclass.standard [index ...]: one line per candidate (default: every candidate whose specification has
one of the kinds "catalogue", "sce", "explicit"); the exit status is 0 exactly when all of them are identified."""
import sys
import time

from . import KINDS, candidates, verify
from .. import data, identify


def main(argv):
    """Compare the constructed characters with the candidates named in argv (all of this family when empty) on 16
    coefficients and print one line each, then the totals per kind."""
    indices = [int(a) for a in argv] or candidates()
    ok, totals = True, {k: [0, 0, 0.0] for k in KINDS}
    for index in indices:
        c = data.candidate(index)
        e = identify.identification(index)
        t0 = time.time()
        try:
            res = verify(index)
            good = res["identified"]
            verdict = "identified" if good else "NOT identified (the characters differ)"
            mods = res["modules"]
        except KeyError as exc:
            print(f"candidate {index}: {exc.args[0]}")
            ok = False
            continue
        except Exception as exc:                          # a failure must not hide the other results
            good, verdict, mods = False, f"NOT identified ({type(exc).__name__}: {exc})", "?"
        ok = ok and good
        t = totals[e["kind"]]
        t[0] += 1
        t[1] += bool(good)
        t[2] += time.time() - t0
        name = e["description"] or " x ".join(str(b) if isinstance(b, str) else f"[candidate {b.get('candidate')}]"
                                              for b in e["spec"].get("blocks", e["spec"].get("models", [])))
        print(f"candidate {index} ({c['atlas_id']}, c = {c['c']}): {verdict}; {e['kind']}: {name}; {mods} modules, "
              f"16 coefficients; {time.time() - t0:.3f} s", flush=True)
    for k in KINDS:
        n, good, sec = totals[k]
        if n:
            print(f"{k}: {good} of {n} identified, {sec:.2f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
