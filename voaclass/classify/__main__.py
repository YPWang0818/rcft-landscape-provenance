"""python -m voaclass.classify [all | T | L | G | R | O | S | n ...] [--jobs N] [--json FILE]

Classify the identified standard candidates (voaclass.classify.classify) and compare each result with
data/classifications.json (method group, number of VOAs, hypotheses).  `all`: the 574 candidates; a group letter: the
candidates recorded under that group; numbers: those candidates.  One line per candidate; the exit status is 0 exactly
when every result agrees with the data.  Candidates of one modular datum run in one worker (the spaces of forms are
computed once per datum and process).
"""
import argparse
import collections
import json
import multiprocessing
import sys
import time

from . import ORDER, candidates, classify_many as _run, compare, recorded


def _summary(res):
    """theorem and algebra of the family that decided, or the reason it did not."""
    parts = []
    for g, d in res["details"].items():
        if d["status"] == "classified":
            for a in d.get("per_algebra", []):
                N = a.get("N")
                extra = f" N={','.join(map(str, N)) if isinstance(N, list) else N}" if N else ""
                parts.append(f"{a.get('theorem', '?')}: {' + '.join(a['algebra'])}{extra} -> {a['n_classes']}")
        else:
            parts.append(f"{g} open: {d.get('why', '')}")
    return "; ".join(parts)


def _groups(indices):
    from .. import data
    by = collections.defaultdict(list)
    for i in indices:
        c = data.candidate(i)
        by[c["atlas_id"]].append(i)
    return sorted(by.values(), key=lambda g: -len(g))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m voaclass.classify", description=__doc__.split("\n\n")[1])
    ap.add_argument("which", nargs="*", default=["T"], help="all | a method group | candidate numbers (default: T)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (default 1)")
    ap.add_argument("--json", metavar="FILE", help="also write the full results to FILE")
    args = ap.parse_args(argv)
    indices = []
    for w in args.which:
        if w == "all":
            indices += candidates()
        elif w in ORDER:
            indices += candidates(w)
        else:
            indices.append(int(w))
    indices = sorted(set(indices))
    t0 = time.time()
    results = []
    if args.jobs > 1:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(args.jobs) as pool:
            for chunk in pool.imap_unordered(_run, _groups(indices)):
                for r in chunk:
                    results.append(r)
                    _line(r)
    else:
        for i in indices:
            r = _run([i])[0]
            results.append(r)
            _line(r)
    results.sort(key=lambda r: r["candidate"])
    bad = [r for r in results if r["status"] == "error" or compare(r)]
    cnt = collections.Counter((r["method"], r["n_voas"]) for r in results)
    print(f"\n{len(results)} candidates in {time.time() - t0:.0f} s; by (method, VOAs): "
          + ", ".join(f"{k}: {v}" for k, v in sorted(cnt.items(), key=str)))
    print("agreement with data/classifications.json: " + ("all" if not bad else
          f"{len(results) - len(bad)} of {len(results)}; differ: " + " ".join(str(r["candidate"]) for r in bad)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1, default=str)
    return 0 if not bad else 1


def _line(r):
    i = r["candidate"]
    if r["status"] == "error":
        print(f"No. {i:3d}  ERROR {r['error']}", flush=True)
        return
    e = recorded(i)
    diff = compare(r)
    flag = "ok" if not diff else "DIFFERS in " + ",".join(diff) + f" (data: {e.get('method')}, {e.get('n_voas')}, " \
                                                                 f"{e.get('hypotheses')})"
    print(f"No. {i:3d}  {r['status']:10s} method={r['method'] or '-'} VOAs={r['n_voas'] if r['n_voas'] is not None else '-'}"
          f" hyp={','.join(r['hypotheses'] or []) or '-':6s} {r['seconds']:6.1f} s  {flag}  {_summary(r)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
