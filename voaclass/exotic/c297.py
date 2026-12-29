"""
No. 297 (Part III, Section "No. 297: a principal sl_2 in V_{A_6}"): U = <s, Y> inside V_{A_6}, s the principal sl_2 of sl_7, Y a
45-dimensional space of quasi-primary affine primaries of weight two over K = Q(sqrt -11).  Data: data/exotic/297/construction.json.

    verify(mode="mock") -> {"candidate": 297, "statements": [...], "seconds": ...}
    python -m voaclass.exotic 297 [--mode mock|smoke|full]

Stages (voaclass.exotic.stage; the computations are in voaclass.exotic.principal): weight_two, unitarity, virasoro, shape, top,
certificate, bound, ranks, singular (heavy: shipped records of full runs of this repository), moment, category, datum, polar.  The strong-generation certificate is the route
"w = 4 + Proposition ex-next" (letters: an LLL-reduced integral basis of Y): W_w and the closure at w <= 4 at every ideal of the
primes, the conditions (b) of the proposition (s_(2) W_4 in W_4 for the highest-weight vectors s of Y_(0) Y), the bound for words of
weight <= 5, the ranks of R_w, D'_w at one ideal over p_0 and the count dim R_5-perp <= sum (J + 1) m_J = rank D'_5.
"""
import os
import time

from . import principal as pr
from . import stage

CANDIDATE = 297
SPEC = {
    "candidate": 297, "n": 7, "construction": os.path.join(stage.ROOT, "data", "exotic", "297", "construction.json"),
    "p0": 2097143, "atlas": "B10-00224", "neighbour": 298, "polar_object": 1,
    "dim_U": [1, 3, 54, 277, 1338, 5085], "dim_V": [1, 48, 489, 2842, 13083, 50520], "dim_R": [None, 45, 435, 2565, 11745, 45435],
    "w": 4, "Y0Y_hw": 29,
    "decomposition": ("29/44", {"1/2": "90/11"}),
    "bound": ("45/11", "29/44"), "sector_wmax": {0: 2, 1: 4, 2: 4, 3: 4},
    "sigma2": ["1/8", "1/7"], "h_min": "1/29", "moment_upper": [0, 1, 2], "moment_lower": [0, 3, 4, 5],
    "global_dimension": ("693/2", "77/2", 77), "datum_hits": ["B10-00224", "B10-00227"], "known_spins": [],
    "averages": {"1/2": ["1/24", "11/90"]}, "pairs": {"0": 68, "1": 66, "2": 65, "3": 65},
}


def S(name, compute, **kw):
    return stage.Stage(CANDIDATE, name, lambda params, f=compute: f(SPEC, params), **kw)


STAGES = {
    "weight_two": S("weight_two", pr.st_weight_two),
    "unitarity": S("unitarity", pr.st_unitarity),
    "virasoro": S("virasoro", pr.st_virasoro),
    "shape": S("shape", pr.st_shape),
    "top": S("top", pr.st_top),
    "certificate": S("certificate", pr.st_certificate, full={"wmax": 4, "primes": 3, "ideals": 2},
                     smoke={"wmax": 4, "primes": 1, "ideals": 1}, heavy=True,
                     check=lambda r: pr.check_certificate(SPEC, r), compare=lambda s, f: pr.compare_certificate(SPEC, s, f),
                     plan=lambda prm: pr.plan_certificate(SPEC, prm)),
    "bound": S("bound", pr.st_bound, full={"wmax": 5}, smoke={"wmax": 4}, heavy=True,
               check=lambda r: pr.check_bound(SPEC, r), compare=lambda s, f: pr.compare_bound(s, f)),
    "ranks": S("ranks", pr.st_ranks, full={"top": 4}, smoke={"top": 3, "next": False, "count": False}, heavy=True,
               check=lambda r: pr.check_ranks(SPEC, r), compare=lambda s, f: pr.compare_ranks(SPEC, s, f)),
    "singular": S("singular", pr.st_singular, full={"sectors": [0, 1, 2, 3]},
                  smoke={"sectors": [0, 1], "wmax": 2, "lev_max": 3, "pairs": {"0": [[2, 0], [2, 4], [3, 0], [3, 10]],
                                                                               "1": [[1, 2], [2, 0], [2, 6]]}},
                  heavy=True, check=lambda r: pr.check_singular(SPEC, r), compare=lambda s, f: pr.compare_singular(SPEC, s, f),
                  plan=lambda prm: pr.plan_singular(SPEC, prm)),
    "moment": S("moment", pr.st_moment),
    "category": S("category", pr.st_category),
    "datum": S("datum", pr.st_datum),
    "polar": S("polar", pr.st_polar, full={"prec": 256, "N": 20}),
}
ORDER = tuple(STAGES)


def statements(R, mode):
    return pr.statements(SPEC, R, mode)


def verify(mode="mock", log=print, stages=ORDER):
    t0 = time.time()
    R = {name: stage.statement_record(STAGES[name], stage.run(STAGES[name], mode, log=log), mode) for name in stages}
    sts = statements(R, mode) if set(stages) == set(ORDER) else []
    return {"candidate": CANDIDATE, "mode": mode, "statements": sts, "ok": all(s["ok"] for s in sts),
            "seconds": round(time.time() - t0, 1)}
