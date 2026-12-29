"""python -m voaclass.exotic CANDIDATE [--mode mock|smoke|full] [--stages A,B,...] [--plan [--verbose]] [--promote [--force]]
                                   [--json FILE]

Verify the computations of Part III for an exotic candidate: one line per statement of the paper (label, how it was established,
OK / FAILED), then the total time.  The exit status is 0 exactly when every statement is confirmed.

--stages runs only the given stages (no statements; for the server queue, scripts/exotic-full-run.sh; exit status 75 when a
stage, or a work unit it needs, is being computed by another process); --plan (with --mode full)
lists the heavy stages, their work units, which are finished (from the checkpoints in logs/exotic/) and a rough estimate, and runs
nothing; --promote (with --mode full) copies the full-mode results of the heavy stages over their shipped records (doc/exotic.md).
"""
import argparse
import importlib
import json
import sys

CANDIDATES = {163: "c163", 269: "c269", 297: "c297", 298: "c298", 333: "c333", 341: "c341", 359: "c359", 360: "c360", 399: "c399", 400: "c400", 401: "c401"}


def plan(mod, stages=None):
    """The plans (stage.plan) of the heavy stages of a candidate module, in its order (or of the given stages)."""
    from . import stage
    out = []
    for name in stages or mod.ORDER:
        st = mod.STAGES[name]
        if not st.heavy:
            continue
        params = st.prepare(st.full) if st.prepare else st.full
        out.append(stage.plan(st, params))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m voaclass.exotic", description=__doc__.split("\n\n")[1])
    ap.add_argument("candidate", type=int, help="the candidate's number (163, 269, 297, 298, 333, 341, 359, 360, 399, 400, 401)")
    ap.add_argument("--mode", default="mock", choices=("mock", "smoke", "full"),
                    help="mock: heavy stages from their shipped records; smoke: heavy stages with reduced parameters; full: all")
    ap.add_argument("--stages", metavar="A,B,...", help="run only these stages (comma-separated; no statements)")
    ap.add_argument("--plan", action="store_true", help="list the work units of the heavy stages of the full run; runs nothing")
    ap.add_argument("--verbose", action="store_true", help="with --plan: list every work unit")
    ap.add_argument("--promote", action="store_true",
                    help="with --mode full: make the full-mode results of the (given) heavy stages their shipped records, after "
                         "each stage's check; the previous records go to data/exotic/records/<candidate>/previous/")
    ap.add_argument("--force", action="store_true", help="with --promote: skip the check")
    ap.add_argument("--json", metavar="FILE", help="write the statements with their values (or the plan) to FILE")
    a = ap.parse_args(argv)
    if a.candidate not in CANDIDATES:
        ap.error(f"No. {a.candidate} is not an exotic candidate with code here; choose one of {sorted(CANDIDATES)}")
    mod = importlib.import_module(f"voaclass.exotic.{CANDIDATES[a.candidate]}")
    stages = None
    if a.stages:
        stages = [s.strip() for s in a.stages.split(",") if s.strip()]
        bad = [s for s in stages if s not in mod.STAGES]
        if bad:
            ap.error(f"unknown stages {bad}; No. {a.candidate} has {', '.join(mod.ORDER)}")
    if a.promote:
        from . import stage as stg
        if a.mode != "full":
            ap.error("--promote takes the results of the full run: use it with --mode full")
        rc = 0
        for name in stages or mod.ORDER:
            st = mod.STAGES[name]
            if not st.heavy:
                continue
            params = st.prepare(st.full) if st.prepare else st.full
            try:
                print(f"  {name}: {stg.promote(st, params, force=a.force)}")
            except (FileNotFoundError, AssertionError, KeyError) as e:
                print(f"  {name}: NOT promoted ({type(e).__name__}: {e})")
                rc = 1
        return rc
    if a.plan:
        from .stage import format_plan
        if a.mode != "full":
            ap.error("--plan describes the full run: use it with --mode full")
        pl = plan(mod, stages)
        for p in pl:
            print(format_plan(p, verbose=a.verbose))
        left = [p["stage"] for p in pl if not p["done"]]
        print(f"No. {a.candidate}: {len(pl) - len(left)} of {len(pl)} heavy stages done" + (f"; left: {', '.join(left)}" if left else ""))
        if a.json:
            with open(a.json, "w") as f:
                json.dump(pl, f, indent=1, default=str)
        return 0
    from .stage import Busy
    try:
        res = mod.verify(a.mode, stages=tuple(stages)) if stages else mod.verify(a.mode)
    except Busy as e:
        print(f"No. {a.candidate}: busy, nothing recorded ({e})")
        return 75
    if stages and set(stages) != set(mod.ORDER):
        print(f"No. {a.candidate}: stages {', '.join(stages)} done ({a.mode}, {res['seconds']} s)")
        return 0
    for s in res["statements"]:
        print(f"  {'OK    ' if s['ok'] else 'FAILED'} {s['label']:44s} [{s['how']}]")
    print(f"No. {a.candidate}: {'all' if res['ok'] else 'NOT all'} {len(res['statements'])} statements confirmed "
          f"({a.mode}, {res['seconds']} s)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
