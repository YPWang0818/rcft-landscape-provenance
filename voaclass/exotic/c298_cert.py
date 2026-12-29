"""
No. 298: the multimodular strong-generation certificate, its magnitude bound and the ranks at one prime ideal, computed by the C
programs of c-src/c298 (`make -C c-src/c298`; built on first use), and the checks of their records.

    write_input(G, p, r, path, seed=None)    the generators reduced at the prime ideal (p, sqrt(-11) -> r) for c298_cert
    write_exact(G, path)                     the exact generators (rational coordinates over F) for c298_bound
    run_cert(G, p, r, top, t7=None, p0=False, allmodes=False)     -> the JSON record of c298_cert (W'_n, closure, ranks)
    run_bound(G)                             -> the JSON record of c298_bound (log10 B)
    run_gap(G, gap)                          -> the exact check of the gap (c298_gap) with the shipped recipe and coefficients
    python_raising_ranks(G, p, r, top)       the oracle for small cases: dim W'_n (n <= top) from exact products reduced at the
                                             ideal (voaclass.exotic.exact), independent of the C programs

    st_certificate / check_certificate / compare_certificate / plan_certificate
    st_bound / check_bound
    st_ranks / check_ranks / compare_ranks

The certificate of the paper: at both prime ideals over each prime, W'_n for n <= 5 (dimensions 1, 14, 120, 519, 2130, 7318), the 13
blocks (6; varpi + delta) (together 4518) and (7; varpi) (992), varpi = (1, 1), and the closure under the non-raising letters
without failure; the product of the primes exceeds 2B.  A record converted from the original run (21-bit primes) and a record of a
full run of this repository (62-bit primes) are checked alike; only a converted record must have the 48 ideals of that run.
"""
import json
import math
import os
import subprocess
import tempfile
import time

from . import stage
from ._clib import _CSRC

DIM_U = [1, 14, 120, 519, 2130, 7318]
W6_TOTAL, W7_TOTAL = 4518, 992
VARPI = (1, 1)


def binary(name):
    path = os.path.join(_CSRC, "build", f"c298_{name}")
    src = [os.path.join(_CSRC, "c298", f) for f in ("cert.c", "bound.c", "gap.c", "core.h")] + [os.path.join(_CSRC, "lvoa", "lvoa.c")]
    if not os.path.exists(path) or any(os.path.getmtime(s) > os.path.getmtime(path) for s in src):
        subprocess.run(["make", "-C", os.path.join(_CSRC, "c298")], check=True, capture_output=True, timeout=600)
    return path


def _key_line(key):
    beta, osc = key
    return " ".join(map(str, beta)) + f" {len(osc)} " + " ".join(f"{m} {i}" for m, i in osc)


def _residue(K, co, den, r, p):
    a = co[0] + co[1] * r if len(co) > 1 else co[0]
    return a % p * pow(den, -1, p) % p


def write_input(G, p, r, path, seed=None):
    """The input of c298_cert at the ideal (p, sqrt(-11) -> r): the 14 currents, omega and the seed (default: the seed of U)."""
    seed = G.seed if seed is None else seed
    gens = [(1, x) for x in G.currents] + [(2, G.omega), (3, seed)]
    lines = [f"p {p}", f"r {G.r}", "G " + " ".join(str(x) for row in G.G for x in row),
             "forms 2 1 " + " ".join(map(str, G.forms[0])) + " " + " ".join(map(str, G.forms[1])), f"gens {len(gens)}"]
    for g, v in gens:
        terms = [(k, _residue(G.K, co, v.den, r, p)) for k, co in sorted(v.co.items())]
        terms = [(k, c) for k, c in terms if c]
        lines.append(f"gen {g} {len(terms)}")
        lines += [f"{_key_line(k)} {c}" for k, c in terms]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_exact(G, path):
    """The input of c298_bound: currents and omega with rational coefficients, the seed as y = (a/b) p1 + p2 (two rational
    coefficients per key)."""
    from fractions import Fraction as F
    lines = [f"r {G.r}", "G " + " ".join(str(x) for row in G.G for x in row),
             "forms 2 1", " ".join(map(str, G.forms[0])), " ".join(map(str, G.forms[1])), "gens 16"]

    def q(x):
        x = F(x)
        return f"{x.numerator}/{x.denominator}"
    for g, v in [(1, x) for x in G.currents] + [(2, G.omega)]:
        terms = sorted(v.co.items())
        lines.append(f"gen {g} {len(terms)} Q")
        lines += [f"{_key_line(k)} {q(F(co[0], v.den))}" for k, co in terms]
    p1, p2 = G.p
    a, b = G.ab                                    # a/b = a + b sqrt(-11) = (ya + yb sqrt(-11)) / yd
    yd = math.lcm(a.denominator, b.denominator)
    ya, yb = int(a * yd), int(b * yd)
    keys = sorted(set(p1.co) | set(p2.co))
    lines.append(f"gen 3 {len(keys)} Y {ya} {yb} {yd}")
    for k in keys:
        c0 = F(p1.co.get(k, (0, 0))[0], p1.den)
        c1 = F(p2.co.get(k, (0, 0))[0], p2.den)
        lines.append(f"{_key_line(k)} {q(c0)} {q(c1)}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _run(args, log=None, timeout=None):
    t0 = time.time()
    res = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if res.returncode:
        raise RuntimeError(f"{os.path.basename(args[0])} failed ({res.returncode}): {res.stderr[-2000:]}")
    if log:
        log(res.stderr.strip().split("\n")[-1] if res.stderr.strip() else "")
    out = json.loads(res.stdout)
    out["wall_seconds"] = round(time.time() - t0, 1)
    out["log_tail"] = res.stderr.strip().split("\n")[-40:]
    return out


def run_cert(G, p, r, top, t7=None, p0=False, allmodes=False, seed=None, log=None, timeout=None):
    if top < 3:
        raise ValueError("c298_cert needs top >= 3 (the weight of the seed)")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "in.txt")
        write_input(G, p, r, path, seed=seed)
        args = [binary("cert"), path, str(top)] + (["p0"] if p0 else []) + (["allmodes"] if allmodes else [])
        if t7 is not None:
            args += ["t7", str(t7[0]), str(t7[1])]
        out = _run(args, log=log, timeout=timeout)
    out["ideal"] = [int(r)]
    return out


def run_bound(G, log=None, timeout=None):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "gens.txt")
        write_exact(G, path)
        return _run([binary("bound"), path, str(VARPI[0]), str(VARPI[1])], log=log, timeout=timeout)


def run_gap(G, gap, log=None, timeout=None):
    """gap = data/exotic/298/gap.json: the recipe and the coefficients."""
    with tempfile.TemporaryDirectory() as d:
        g, r, c = (os.path.join(d, f) for f in ("gens.txt", "recipe.txt", "coeffs.txt"))
        write_exact(G, g)
        with open(r, "w") as f:
            f.write("\n".join(gap["recipe"]) + "\n")
        with open(c, "w") as f:
            f.write("\n".join(f"{j} {a} {b}" for j, (a, b) in enumerate(gap["coefficients"])) + "\n")
        return _run([binary("gap"), g, r, c], log=log, timeout=timeout)


def python_raising_ranks(G, p, r, top):
    """dim W'_n, n <= top (<= 3 in practice), at the ideal (p, r): the span of the raising letters (x_(m <= -1), omega_(m <= 0),
    y_(m <= 1), y in Y) on W'_k, k < n, from exact products of independent exact representatives, reduced at the ideal."""
    import numpy as np
    from . import modp
    P = G.prod
    letters = [(1, x) for x in G.currents] + [(2, G.omega)] + [(3, y) for y in G.Y]
    W = {0: [G.vacuum]}
    dims = {0: 1}
    for n in range(1, top + 1):
        cand = []
        for g, t in letters:
            for k in range(n):
                m = g + k - n - 1
                if m > g - 2:
                    continue
                cand += [P(t, m, v) for v in W[k]]
        cand = [v for v in cand if not v.iszero()]
        keys = sorted({k for v in cand for k in v.co})
        idx = {k: i for i, k in enumerate(keys)}
        M = np.zeros((len(cand), len(keys)), dtype=np.uint64)
        for i, v in enumerate(cand):
            for k, co in v.co.items():
                M[i, idx[k]] = _residue(G.K, co, v.den, r, p)
        # independent representatives: the pivot columns of the transpose
        _, piv = modp.rref(np.ascontiguousarray(M.T), p) if len(cand) else (None, [])
        reps, rank = [cand[i] for i in piv], len(piv)
        W[n], dims[n] = reps, rank
    return [dims[n] for n in range(top + 1)]


# ------------------------------------------------------------------------------------------------ the stages
def ideals_of(K, p):
    return [int(t[0]) for t in K.ideals(p)]


def st_certificate(G_factory, params):
    """For each prime (62-bit by default, splitting in F) and its two ideals: W'_n, n <= wmax (and with t7 the blocks of weights 6,
    7), and the closure (c298_cert).  Smoke: one ideal, a lower weight."""
    from . import certificate
    G = G_factory()
    primes = params.get("prime_list")
    if not primes:
        lb = params.get("log10_B")
        if lb is None:
            lb = float(stage.Stage(298, "bound", None).shipped()["bound_log10"])
        primes, _ = certificate.primes_needed(lb, G.K)
        primes = primes[:params.get("primes", len(primes))]
    t7 = tuple(params["t7"]) if params.get("t7") else None
    runs = []
    for p in primes:
        rs = ideals_of(G.K, p)[:params.get("ideals", 2)]

        def one(p=p, rs=rs):
            out = []
            for r in rs:
                rec = run_cert(G, p, r, params["wmax"], t7=t7)
                out.append({"p": int(p), "ideal": [int(r)], "W": rec["W"], "failures": rec["closure"]["failures"],
                            "rows_checked": rec["closure"]["rows_checked"], "letter_block_pairs": rec["closure"]["letter_block_pairs"],
                            "seconds": rec["time_s"]})
            return out
        runs += stage.unit(f"p{p}", one)
    full = sorted({r["p"] for r in runs if len({tuple(x["ideal"]) for x in runs if x["p"] == r["p"]}) == G.K.n})
    return {"source": "computed", "bits": 62, "wmax": params["wmax"], "t7": list(t7) if t7 else None, "runs": runs,
            "primes": sorted({r["p"] for r in runs}), "log10_product": sum(math.log10(p) for p in full)}


def check_certificate(rec, log10_B=None):
    """A certificate record (converted 21-bit or computed 62-bit): at every ideal W'_n = 1, 14, 120, 519, 2130, 7318 (n <= 5), the
    blocks of weight 6 together 4518 and (7; varpi) 992, no failure; every ideal a prime ideal of degree one of F, none twice; the
    stated product = that of the complete primes, and it exceeds 2B (B from the bound record unless given).  A converted record
    must have the 48 ideals (24 primes) of the original run."""
    from . import certificate
    from .field import Field
    K = Field(-11)
    if rec.get("wmax") != 5 or tuple(rec.get("t7") or ()) != VARPI:
        raise AssertionError("the certificate is for the weights <= 5 and the blocks (6; varpi + delta), (7; varpi)")
    for r in rec["runs"]:
        W = {int(k): v for k, v in r["W"].items()}
        if [W.get(n) for n in range(1, 6)] != DIM_U[1:] or W.get(6) != W6_TOTAL or W.get(7) != W7_TOTAL:
            raise AssertionError(f"ideal {r['ideal']} over {r['p']}: dimensions {r['W']}")
        if r["failures"]:
            raise AssertionError(f"ideal {r['ideal']} over {r['p']}: {r['failures']} failures")
    if log10_B is None:
        log10_B = float(stage.Stage(298, "bound", None).shipped()["bound_log10"])
    full = certificate.check_ideals(K, [(r["p"], r["ideal"]) for r in rec["runs"]], log10_2B=log10_B + math.log10(2),
                                    stated_log10_product=rec["log10_product"])
    if sorted(int(p) for p in rec["primes"]) != sorted({int(r["p"]) for r in rec["runs"]}):
        raise AssertionError("the primes of the record and of its runs disagree")
    if rec.get("source", "computed") != "computed" and (len(rec["runs"]) != 48 or len(full) != 24):
        raise AssertionError("the converted record must have the 48 ideals over the 24 primes of the original run")
    return full


def compare_certificate(smoke, full):
    for r in smoke["runs"]:
        W = {int(k): v for k, v in r["W"].items()}
        top = smoke["wmax"]
        if [W.get(n) for n in range(1, top + 1)] != DIM_U[1:top + 1] or r["failures"]:
            raise AssertionError(f"smoke run {r} disagrees with the record")


def plan_certificate(params):
    from . import certificate
    from .field import Field
    K = Field(-11)
    primes = params.get("prime_list")
    if not primes:
        lb = float(stage.Stage(298, "bound", None).shipped()["bound_log10"])
        primes, _ = certificate.primes_needed(lb, K)
    return certificate.prime_plan(primes, params.get("ideals", 2), "W'_n (n <= 5, blocks (6; varpi + delta), (7; varpi)) and the "
                                  "closure at each ideal (original run: about 1550 s per ideal at 21 bits, 6 GB)")


def st_bound(G_factory, params):
    from . import certificate
    G = G_factory()
    rec = run_bound(G)
    primes, tot = certificate.primes_needed(rec["bound_log10"], G.K)
    rec.update({"primes_62bit": primes, "log10_product_62bit": tot, "source": "computed"})
    rec.pop("log_tail", None)
    return rec


def check_bound(rec):
    """log10 B is at least every entry of the table (pairings at the weights <= 5 and 7, with and without zeta), Delta = 120,
    the seed checks (L_1 y = 0, x_(1) y = 0) passed and N_1 has rank 34."""
    lg = rec["log10"]
    top = max(max(v["pair"], v["zeta"]) for v in lg.values())
    if not (rec["bound_log10"] >= top and rec["Delta"] == 120 and rec["L1_seed_nonzero"] == 0 and rec["x1_seed_nonzero"] == 0
            and rec["N1_rank"] == 34 and set(lg) == {"1", "2", "3", "4", "5", "7"}):
        raise AssertionError("the bound record is inconsistent")
    # the rigorous evaluation (exact row sums, upward-rounded arf), present in records computed by the current c298_bound: log10 B is at
    # least every rigorous entry and the exact upper bound.  (The record of 2026-12-26 01:40 predates it: double precision with margins.)
    rg = rec.get("log10_rigorous")
    if rg is None:
        return
    if "arithmetic" not in rec or set(rg) != set(lg):
        raise AssertionError("the bound record has an incomplete rigorous evaluation")
    rtop = max(max(v["pair"], v["zeta"]) for v in rg.values())
    if not (rec["bound_log10"] >= rtop and rec["bound_log10"] >= rec["bound_log10_exact_ub"]):
        raise AssertionError("bound_log10 is below the rigorous evaluation")


def st_ranks(G_factory, params):
    """At one prime ideal over p_0: W', R', N' (the monomials of S') per weight and in the active blocks of weights 6, 7, and the
    nullities of the conditions defining the commutant of g2 on N'_n[0] (c298_cert with p0)."""
    G = G_factory()
    p = params["p0"]
    r = ideals_of(G.K, p)[0]
    t7 = tuple(params["t7"]) if params.get("t7") else None
    allmodes = bool(params.get("allmodes"))          # every non-raising mode in the closure (the original run at p_0)
    rec = run_cert(G, p, r, params["top"], t7=t7, p0=True, allmodes=allmodes)
    rec.pop("log_tail", None)
    rec.update({"source": "computed", "top": params["top"], "t7": list(t7) if t7 else None, "allmodes": allmodes})
    if params.get("raising6"):
        # Step 5: the raising words on 1 in every block of weight <= 6 at the same ideal (c298_cert with TOP = 6): dim U_6 >= W'_6
        r6 = run_cert(G, p, r, 6)
        rec["raising_rank_weight6"] = {"p": int(p), "ideal": [int(r)], "rank": int(r6["W"]["6"]),
                                       "dims": [1] + [int(r6["W"][str(n)]) for n in range(1, 7)],
                                       "closure_failures": r6["closure"]["failures"], "seconds": r6.get("time_s")}
    return rec


def check_ranks(rec):
    """At p_0: rank W' + rank R' = dim V_n for n <= 5 and = the size of each active block of weights 6, 7; rank N' >= rank W'; the
    nullities 1, 1, 2, 2, 4 of the commutant conditions at n = 2..6; in the block (6; 0) the bounds meet (1236 + 8188 = 9424)."""
    p0 = rec["p0"]
    W = {int(k): v for k, v in rec["W"].items()}
    for n in range(1, 6):
        if W[n] + p0["rankR"][n - 1] != p0["dimV"][n - 1] or p0["rankN"][n - 1] < W[n] or W[n] != DIM_U[n]:
            raise AssertionError(f"weight {n}: W' {W[n]} + R' {p0['rankR'][n - 1]} != dim V {p0['dimV'][n - 1]}")
    act = {(b[0], b[1], b[2]): b[3:] for b in p0["active"]}
    for key, (size, w, rr, nn) in act.items():
        if w + rr < size or nn < w:
            raise AssertionError(f"active block {key}: W' {w} + R' {rr} < {size} or N' {nn} < W'")
    if act.get((6, 0, 0), [None])[:3] != [9424, 1236, 8188]:
        raise AssertionError("the block (6; 0) is not (9424, 1236, 8188)")
    if [p0_null for _, p0_null in (rec["C_nullity"][str(n)] for n in range(2, 7))] != [1, 1, 2, 2, 4]:
        raise AssertionError("the commutant nullities are not 1, 1, 2, 2, 4")
    if p0["blocks_not_complementary"] or p0["blocks_N_short"]:
        raise AssertionError("a block is not complementary")
    r6 = rec.get("raising_rank_weight6")
    if r6 is None or r6["rank"] != 23412 or list(r6["dims"]) != DIM_U + [23412] or r6.get("closure_failures", 0):
        raise AssertionError(f"the raising rank at weight 6 is not 23412: {r6}")


def compare_ranks(smoke, full):
    top = smoke["top"]
    for n in range(1, top + 1):
        if smoke["W"][str(n)] != full["W"][str(n)] or smoke["p0"]["rankR"][n - 1] != full["p0"]["rankR"][n - 1]:
            raise AssertionError(f"weight {n} differs")
