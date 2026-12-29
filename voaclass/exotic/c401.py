"""
No. 401 (Part III, Section "No. 401: a principal sl_2 in V_{A_8}"): U = <s, Y> inside V_{A_8}, s the principal sl_2 of sl_9, Y a
114-dimensional space of quasi-primary affine primaries of weight two over K = Q(sqrt -3).  Data: data/exotic/401/construction.json.

    verify(mode="mock") -> {"candidate": 401, "statements": [...], "seconds": ...}
    python -m voaclass.exotic 401 [--mode mock|smoke|full]

Stages (computations in voaclass.exotic.principal): weight_two, unitarity, virasoro, potts, shape, top, certificate (heavy), bound
(heavy), ranks (heavy), singular (heavy), moment, category, datum, polar.  The certificate is Proposition ex-next with w = 4: W_w
and the closure for w <= 4 at both ideals of each prime, s_(2) W_4 in W_4 for the 73 highest-weight vectors of Y_(0) Y, the bound
for words of weight <= 5, the ranks at p_0 and the count sum (J + 1) m_J = rank D'_5 = 29524.
"""
import os
import time

from . import principal as pr
from . import stage

CANDIDATE = 401
SPEC = {
    "candidate": 401, "n": 9, "construction": os.path.join(stage.ROOT, "data", "exotic", "401", "construction.json"),
    "p0": 2097133, "atlas": "B12-00282", "neighbour": 402, "polar_object": 1,
    "dim_U": [1, 3, 123, 959, 5998, 29524], "dim_V": [1, 80, 1376, 11592, 71028, 352504],
    "w": 4, "Y0Y_hw": 73, "moments": (11936, 3203456),
    "decomposition": ("61/117", {"1/2": "112/13", "4/5": "35/13"}),
    "averages": {"1/2": ["1/24", "839/10010", "1/6486480"], "4/5": ["2/45", "369/3575", "-1/2027025"]},
    "bound": ("238/39", "61/117"), "sector_wmax": {0: 3, 1: 3, 2: 3, 3: 3, 4: 3},
    "sigma2": ["1/10", "1/9"], "h_min": "1/61", "moment_upper": [0, 1, 2], "moment_lower": [0, 3, 4, 5],
    "global_dimension": ("1287/2", "351/2", 13), "datum_hits": ["B12-00071", "B12-00281", "B12-00282"],
    "known_spins": ["4/9", "7/9", "1/9"], "lowest_weights": {9: "10/9"},
    "pairs": {"0": 154, "1": 147, "2": 146, "3": 146, "4": 144},
}


def S(name, compute, **kw):
    return stage.Stage(CANDIDATE, name, lambda params, f=compute: f(SPEC, params), **kw)


STAGES = {
    "weight_two": S("weight_two", pr.st_weight_two),
    "unitarity": S("unitarity", pr.st_unitarity),
    "virasoro": S("virasoro", pr.st_virasoro),
    "potts": S("potts", pr.st_potts),
    "shape": S("shape", pr.st_shape),
    "top": S("top", pr.st_top),
    "certificate": S("certificate", pr.st_certificate, full={"wmax": 4, "primes": 6, "ideals": 2},
                     smoke={"wmax": 3, "primes": 1, "ideals": 1, "next": False}, heavy=True,
                     check=lambda r: pr.check_certificate(SPEC, r), compare=lambda s, f: pr.compare_certificate(SPEC, s, f),
                     plan=lambda prm: pr.plan_certificate(SPEC, prm)),
    "bound": S("bound", pr.st_bound, full={"wmax": 5}, smoke={"wmax": 4}, heavy=True,
               check=lambda r: pr.check_bound(SPEC, r), compare=lambda s, f: pr.compare_bound(s, f)),
    "ranks": S("ranks", pr.st_ranks, full={"top": 4}, smoke={"top": 3, "next": False, "count": False}, heavy=True,
               check=lambda r: pr.check_ranks(SPEC, r), compare=lambda s, f: pr.compare_ranks(SPEC, s, f)),
    "singular": S("singular", pr.st_singular, full={"sectors": [0, 1, 2, 3, 4]},
                  smoke={"sectors": [0, 2], "wmax": 2, "lev_max": 4,
                         "pairs": {"0": [[1, 4], [1, 16], [2, 0], [2, 12], [2, 24], [3, 6], [4, 8]],
                                   "2": [[1, 2], [1, 10], [1, 22]]}},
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
