"""python -m voaclass [--json FILE] [index ...]
python -m voaclass --identifications [--json FILE] [index ...]

End-to-end check of the exclusions: for every excluded candidate (or the ones named) refute every current algebra that stage A
leaves (voaclass.exclusions), from the data files of this repository alone, and print one line per candidate.  The exit status is
0 exactly when every exclusion and every check below is confirmed.

Independent checks: No. 220 and the vectors B08-00290/0,1,2, B12-01183/1,1,0,1, B12-01183/2,0,0,1 are also excluded by
enumerating embeddings in holomorphic vertex operator algebras
(voaclass.gluing), and so are two of the vectors that stage A drops by its gluing test (they are not candidates;
data/stage_a/dropped.json).  The controls are candidates that are NOT excluded: the same code must reproduce them (No. 89 as a
commutant in the E8 lattice vertex operator algebra; Nos. 310, 311, 312 at central charge 24).
"""
import argparse
import json
import sys
import time

DROPPED = (("gluing", "B12-00579/1,1,1", "gluing principle, host of central charge 16"),
           ("gluing24", "B10-00303/0,1,2", "gluing principle, hosts of central charge 24"))
SECOND = {n: ("gluing", "gluing principle, host of central charge 8 or 16") for n in ("B08-00290/0,1,2", 220, "B12-01183/1,1,0,1", "B12-01183/2,0,0,1")}
CONTROLS = (("gluing", 89), ("gluing24", 310), ("gluing24", 311), ("gluing24", 312))


def _family(name):
    import importlib
    return importlib.import_module(f"voaclass.{name}")


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_plain(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m voaclass", description=__doc__.split("\n\n")[1])
    ap.add_argument("index", nargs="*", type=lambda x: int(x) if x.isdigit() else x,
                    help="candidate numbers, or names <Atlas identifier>/<a> of vectors without a number (default: all excluded)")
    ap.add_argument("--json", metavar="FILE", help="also write the full results (with details) to FILE")
    ap.add_argument("--no-controls", action="store_true", help="skip the candidates that must not be excluded")
    ap.add_argument("--no-cross-checks", action="store_true",
                    help="skip the second arguments (holomorphic hosts) of No. 220 and three of the twelve vectors")
    ap.add_argument("--identifications", action="store_true",
                    help="instead: build every identification of data/identifications.json and compare with its candidate")
    args = ap.parse_args(argv)
    if args.identifications:
        return identifications_main(args)

    from . import data
    from .vvmf import engine
    if not engine.available():
        print("the C programs are not built: run  make -C c-src/vvmf  (and, optionally, make -C c-src/residue)")
        return 2
    cands = {c["index"]: c for c in data.candidates()}
    from . import exclusions
    results, ok, t0 = [], True, time.time()
    print(f"{'No.':>4}  {'modular datum':<13} {'c':>7}  {'argument':<52} {'result':<12} {'time':>7}")
    order = lambda n: (isinstance(n, str), str(n) if isinstance(n, str) else n)        # the candidates, then the named vectors
    todo = [n for n in sorted(exclusions.ARGUMENTS, key=order) if not args.index or n in args.index]

    def run(index, verify, label, role, family=None):
        t1 = time.time()
        try:
            r = verify(index)
            good = bool(r["excluded"])
            verdict = "excluded" if good else "NOT EXCLUDED"
        except Exception as exc:                          # a failure must not hide the other results
            r = {"candidate": index, "error": f"{type(exc).__name__}: {exc}"}
            verdict, good = "ERROR", False
        c = cands[index] if index in cands else data.candidate(index)
        name = f"{index:>4}" if isinstance(index, int) else f"{index:<18}"
        print(f"{name}  {c['atlas_id']:<13} {c['c']:>7}  {label[:52]:<52} {verdict:<12} {time.time() - t1:6.1f}s", flush=True)
        results.append({**_plain(r), "role": role, "argument": label, "confirmed": good, **({"family": family} if family else {})})
        return good
    for index in todo:
        ok = run(index, exclusions.verify, exclusions.ARGUMENTS[index], "exclusion") and ok
    if not args.no_cross_checks and any(n in SECOND for n in todo):
        print("second arguments (independent):")
        for index in todo:
            if index in SECOND:
                family, label = SECOND[index]
                ok = run(index, _family(family).verify, label, "cross-check", family) and ok
    if not args.index:
        print("vectors that pass the tests of stage A on V_1 and are excluded here (not candidates; two of them again by the embeddings):")
        for name, key, label in [(None, k, a) for k, a in exclusions.SURVIVORS.items()] + list(DROPPED):
            t1 = time.time()
            try:
                r = (_family(name) if name else exclusions).verify(key)
                good = bool(r["excluded"])
                verdict = "excluded" if good else "NOT EXCLUDED"
            except Exception as exc:
                r = {"candidate": key, "error": f"{type(exc).__name__}: {exc}"}
                verdict, good = "ERROR", False
            ok = ok and good
            print(f"      {key:<26}  {label:<48} {verdict:<12} {time.time() - t1:6.1f}s", flush=True)
            results.append({**_plain(r), "family": name, "role": "dropped vector", "argument": label, "confirmed": good})
    n_ctrl = 0
    if not args.index and not args.no_controls:
        print("controls (these candidates are realized and must not be excluded):")
        for name, index in CONTROLS:
            t1 = time.time()
            try:
                r = _family(name).verify(index)
                good = not r["excluded"]
                verdict = "not excluded" if good else "EXCLUDED"
            except Exception as exc:
                r = {"candidate": index, "error": f"{type(exc).__name__}: {exc}"}
                verdict, good = "ERROR", False
            ok = ok and good
            n_ctrl += 1
            c = cands[index]
            print(f"{index:>4}  {c['atlas_id']:<13} {c['c']:>7}  {'control (' + name + ')':<48} {verdict:<12} {time.time() - t1:6.1f}s", flush=True)
            results.append({**_plain(r), "family": name, "role": "control", "confirmed": good})
    n = sum(1 for r in results if r["role"] == "exclusion")
    n_ok = sum(1 for r in results if r["role"] == "exclusion" and r["confirmed"])
    x = [r for r in results if r["role"] == "cross-check"]
    c_ok = sum(1 for r in results if r["role"] == "control" and r["confirmed"])
    dropped = [r for r in results if r["role"] == "dropped vector"]
    print(f"{n_ok} of {n} exclusions confirmed"
          + (f", {sum(r['confirmed'] for r in x)} of {len(x)} second arguments" if x else "")
          + (f", {sum(r['confirmed'] for r in dropped)} of {len(dropped)} further vectors excluded" if dropped else "")
          + (f", {c_ok} of {n_ctrl} controls reproduced" if n_ctrl else "")
          + f"; {time.time() - t0:.0f} s" + ("" if ok else "   ** FAILURES **"))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"confirmed": ok, "results": results}, f, indent=1)
    return 0 if ok else 1


def identifications_main(args):
    """Every identification (or those of the given candidates): build, compare on 16 coefficients, summarise by kind."""
    import collections
    from . import identify
    entries = [e for e in identify.identifications() if not args.index or e["index"] in args.index]
    t0, results, by_kind = time.time(), [], collections.defaultdict(lambda: [0, 0, 0.0])
    for e in entries:
        t1 = time.time()
        try:
            r = identify.verify(e["index"], 16, alternatives=True)
            good = bool(r["identified"])
        except Exception as exc:
            r = {"candidate": e["index"], "kind": e["kind"], "error": f"{type(exc).__name__}: {exc}", "conditional_on": []}
            good = False
        k = by_kind[e["kind"]]
        k[0] += 1
        k[1] += good
        k[2] += time.time() - t1
        if not good:
            why = ("ERROR " + r["error"] if "error" in r else "NOT IDENTIFIED")
            print(f"{e['index']:>4}  {e['kind']:<26} {why}", flush=True)
        results.append({**_plain(r), "confirmed": good})
    print(f"{'kind':<26} {'candidates':>10} {'identified':>10} {'time':>8}")
    for kind, (n, g, sec) in sorted(by_kind.items(), key=lambda kv: -kv[1][0]):
        print(f"{kind:<26} {n:>10} {g:>10} {sec:7.1f}s")
    alt = collections.Counter({True: "verified", False: "not reproduced", None: "with a building block not implemented"}[
        a["identified"]] for r in results for a in r.get("alternatives", []))
    if alt:
        print("further constructions recorded for the same candidates: "
              + ", ".join(f"{n} {k}" for k, n in sorted(alt.items())))
    n_ok = sum(r["confirmed"] for r in results)
    print(f"{n_ok} of {len(results)} identifications confirmed on 16 coefficients; {time.time() - t0:.0f} s")
    cond = collections.Counter(h for r in results for h in r.get("conditional_on", []))
    none = sum(1 for r in results if not r.get("conditional_on"))
    print(f"{none} on theorems only" + "".join(f"; {n} use the {h}" for h, n in sorted(cond.items())))
    t1, exact = time.time(), [r["candidate"] for r in results if r.get("datum") == "exact"]
    from .standard import modular
    bad = []
    for n in exact:
        try:
            ok = modular.match(n) is not None
        except ArithmeticError:
            ok = False
        if not ok:
            bad.append(n)
    n_ok -= len(bad)
    print(f"modular datum computed and matched for {len(exact) - len(bad)} of {len(exact)}"
          + (f"   ** FAILED: {bad} **" if bad else "") + f"; {time.time() - t1:.0f} s")
    inner = [r["candidate"] for r in results if r.get("datum") == "category of U, exact"]
    print(f"inner orbifolds U // G with the datum of U computed and matched (no hypothesis): {len(inner)}")
    routes = collections.Counter(r.get("datum") for r in results if r.get("datum") not in ("exact", "category of U, exact"))
    print("datum from the category of the construction, computed and matched: "
          + ", ".join(f'{n} "{k}"' for k, n in sorted(routes.items()) if k != "Atlas")
          + f"; from the completeness of the Atlas: {routes.get('Atlas', 0)}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"confirmed": n_ok == len(results), "results": results}, f, indent=1)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
