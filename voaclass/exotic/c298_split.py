"""
No. 298: the Zhu quotient at the trivial torus weight (Proposition "lowest weights" (a)) and the finite systems of Proposition "the
finite check" (the Cartan quotients for the top types sigma_0 = 1, 14 and the top 7, the arrow model for the top 1 + 7, the loop model
for sigma_0 = 27), computed by the C program c298_zhu (c-src/c298/zhu.c; `make -C c-src/c298 zhu`, built on first use) modulo one
prime ideal of F over p < 2^31, and the elimination ideals in h by Singular (Groebner bases modulo p).

    run_zhu(G, p, top, items, workdir)    the C program at the ideal (p, r), r the smaller square root of -11 modulo p (the ideal of
                                          the original runs); items as in zhu.c (common, case:..., arrows:..., loopu:L,R)
    systems_at(G, p, top, workdir, cases=True)   the C program and Singular: the polynomials E_{p,t}(h) of the five top types (the
                                          Cartan types only with cases=True), the Cartan quotients, the pencil at h = 0
    zhu_h0_record(res)                    the record of Proposition "lowest weights" (a) from the run at p_0
    python_oracle(G, p, r, top=3)         dim U[0]_n, the ranks of span{a o b} and span{a * b : b of positive torus weight} from exact
                                          products (independent of the C program), for the comparison on small cases

    st_zhu_h0 / compare_zhu_h0, st_finite_systems / compare_finite_systems    the stages (c298.py)

Every relation used is a product of elements of U computed in V_{A6} (and checked to lie in U); modulo p the systems are necessary
conditions only (Lemma "transfer"): a lowest weight h of a second summand reduces to a root of E_{p,t}.  The random choices (the
projected minors of the rank conditions, the vector X5, the 48 combinations of the relations of the arrow model) only weaken the
systems; they are fixed by the seed of the C program.
"""
import json
import math
import os
import re
import subprocess
import tempfile
import time
from fractions import Fraction as F

from . import stage
from ._clib import _CSRC

P0 = 2097143
PRIMES = (2097143, 2097133, 2097041, 2096957)       # the primes of the original runs (the record), all < 2^31 and split in F
CASES = {"1": "r1:0,0:1:none", "14": "r14:0,1:14:none", "7": "r7:1,0:7:all", "27": "r27:2,0:27:none"}
SYSTEMS = (("1", "Cartan quotient (linear in chi)"), ("14", "Cartan quotient (linear in chi)"),
           ("7", "Cartan quotient, multiplicativity and rank conditions"), ("1+7", "arrow model"), ("27", "loop model"))
KNOWN = {"1": ["0", "1/11", "2/5"], "14": ["5/7", "12/11", "46/55"], "7": ["3/7", "4/11"],
         "1+7": ["9/10", "5/11", "13/11", "0", "1/11", "2/5"], "27": ["1", "6/7", "9/11", "14/11"]}


def binary():
    path = os.path.join(_CSRC, "build", "c298_zhu")
    src = [os.path.join(_CSRC, "c298", f) for f in ("zhu.c", "zhu_arrows.inc", "zhu_loop.inc", "cert.c", "core.h")] + \
        [os.path.join(_CSRC, "lvoa", "lvoa.c")]
    if not os.path.exists(path) or any(os.path.getmtime(s) > os.path.getmtime(path) for s in src):
        subprocess.run(["make", "-C", os.path.join(_CSRC, "c298"), "zhu"], check=True, capture_output=True, timeout=600)
    return path


def ideal_root(K, p):
    """The smaller square root of -11 modulo p: the prime ideal of the original runs."""
    return min(int(t[0]) for t in K.ideals(p))


def run_zhu(G, p, top, items, workdir, ucache=True, log=None, timeout=None):
    from .c298_cert import write_input
    r = ideal_root(G.K, p)
    os.makedirs(workdir, exist_ok=True)
    inp = os.path.join(workdir, "in.txt")
    write_input(G, p, r, inp)
    prefix = os.path.join(workdir, "z")
    args = [binary(), inp, str(top), prefix] + ([f"ucache={os.path.join(workdir, f'u{top}.bin')}"] if ucache else []) + list(items)
    t0 = time.time()
    res = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    with open(os.path.join(workdir, "zhu.log"), "w") as f:
        f.write(res.stderr)
    if res.returncode:
        raise RuntimeError(f"c298_zhu failed ({res.returncode}): {res.stderr[-2000:]}")
    if log:
        log(res.stderr.strip().split("\n")[-1])
    out = json.loads(res.stdout)
    out.update({"ideal": [r], "wall_seconds": round(time.time() - t0, 1)})
    return out


# ------------------------------------------------------------------------------------------------ Singular
def singular(script, timeout=None):
    from ..tools import singular as exe
    res = subprocess.run([exe(), "-q", script], capture_output=True, text=True, timeout=timeout)
    if res.returncode:
        raise RuntimeError(f"Singular failed on {script}: {res.stderr[-1000:]}")
    return res.stdout


def poly_coeffs(s, p, var="h"):
    """A univariate polynomial printed by Singular -> its coefficients modulo p, constant term first."""
    s = s.replace(" ", "").replace("-", "+-")
    c = {}
    for t in s.split("+"):
        if not t:
            continue
        m = re.fullmatch(rf"(-?\d*)\*?({var}(\^(\d+))?)?", t)
        if not m or (m.group(1) in ("", "-") and not m.group(2)):
            raise ValueError(f"term {t!r} of {s!r}")
        a = m.group(1)
        a = 1 if a == "" else (-1 if a == "-" else int(a))
        e = 0 if not m.group(2) else int(m.group(4) or 1)
        c[e] = (c.get(e, 0) + a) % p
    deg = max(c)
    return [c.get(e, 0) for e in range(deg + 1)]


def _block(out, tag):
    """The dimension and the generator of the elimination ideal printed after 'TAG dim' / 'TAG h' (None for the zero ideal)."""
    m = re.search(tag + r" dim\n(-?\d+)\n" + tag + r" h\n(.*?)(?:\n\[1\]:|\n[A-Z]+ dim|\Z)", out, re.S)
    if not m:
        raise ValueError(f"no {tag} block in the Singular output")
    gens = [g.strip() for g in re.findall(r"_\[\d+\]=(.*)", m.group(2))] or [m.group(2).strip()]
    gens = [g for g in gens if g]
    if len(gens) != 1:
        raise ValueError(f"{tag}: the elimination ideal has {len(gens)} generators")
    return int(m.group(1)), (None if gens[0] == "0" else gens[0])


def monic(cf, p):
    inv = pow(cf[-1], -1, p)
    return [c * inv % p for c in cf]


def roots_mod_p(cf, p):
    """The roots in F_p of a polynomial (coefficients constant first) with their multiplicities (FLINT)."""
    from flint import nmod_poly
    f = nmod_poly(cf, p)
    out = []
    for g, e in f.factor()[1]:
        if g.degree() == 1:
            out.append(((-int(g[0])) * pow(int(g[1]), -1, p) % p, int(e)))
    return sorted(out)


def ratrec(a, p):
    """Rational reconstruction of a residue (|num|, den <= sqrt(p/2)), or None."""
    B = math.isqrt(p // 2)
    r0, r1, s0, s1 = p, a % p, 0, 1
    while r1 > B:
        q = r0 // r1
        r0, r1, s0, s1 = r1, r0 - q * r1, s1, s0 - q * s1
    if s1 == 0 or abs(s1) > B:
        return None
    return F(r1, s1)


def pencil_kernel(path, h, p):
    """The functionals chi on the quotient with chi(omega * b) = h chi(b) (all b of weight <= TOP - 2): the dimension of their space
    and whether one has chi(1) != 0 (the pencil file of zhu.c)."""
    import numpy as np
    from . import modp
    with open(path) as f:
        d, nb = map(int, f.readline().split())
        one = [int(x) for x in f.readline().split()]
        rows = []
        for _ in range(nb):
            v = [int(x) for x in f.readline().split()]
            rows.append([(v[k] - h * v[d + k]) % p for k in range(d)])
    if d == 0:
        return 0, False
    M = np.array(rows, dtype=np.uint64).reshape(-1, d) if rows else np.zeros((0, d), dtype=np.uint64)
    R, piv = modp.rref(M, p) if len(rows) else (M, [])
    kernel = d - len(piv)
    if not kernel:
        return 0, False
    # chi(1) vanishes on the whole kernel iff the row "one" lies in the row space of M
    R2, piv2 = modp.rref(np.vstack([M, np.array([one], dtype=np.uint64)]) % p, p)
    return kernel, len(piv2) == len(piv) + 1


def _loop_poly(eqs, p, workdir, timeout=None):
    """The loop model: Singular's elimpart (presolve.lib: linear elimination of variables), then a Groebner basis with the loop
    variables before h and the elimination of the loop variables.  Returns (dimension, generator or None, #variables)."""
    pre_txt = os.path.join(workdir, "loop_pre.txt")
    pre = os.path.join(workdir, "loop_pre.sing")
    with open(pre, "w") as f:
        f.write(f'LIB "presolve.lib";\n< "{eqs}";\nlist Lp = elimpart(I);\nideal I2 = Lp[1];\nideal V2 = variables(I2);\n'
                f'link lk = ":w {pre_txt}";\nwrite(lk, string(V2));\nwrite(lk, "@@");\n'
                'int i; for (i = 1; i <= size(I2); i++) { if (I2[i] != 0) { write(lk, string(I2[i]) + ","); } }\nclose(lk);\nquit;\n')
    singular(pre, timeout=timeout)
    head, body = open(pre_txt).read().split("@@")
    vs = [v.strip() for v in head.strip().split(",") if v.strip()]
    vs = [v for v in vs if v != "h"] + ["h"]
    ren = {v: f"a({i + 1})" for i, v in enumerate(vs[:-1])}
    polys = [re.sub(r"l\((\d+)\)", lambda m: ren["l(%s)" % m.group(1)], q.strip()) for q in body.replace("\n", "").split(",") if q.strip()]
    n = len(vs) - 1
    solve = os.path.join(workdir, "loop_solve.sing")
    with open(solve, "w") as f:
        f.write(f"ring R = {p}, (a(1..{max(n, 1)}), h), (dp({max(n, 1)}), dp(1));\noption(redSB);\nideal I = " + ",\n".join(polys or ["0"]) + ";\n")
        f.write('ideal J = std(I); print("LOOP dim"); print(dim(J));\n')
        f.write("poly pr = 1; int k; for (k = 1; k <= %d; k++) { pr = pr * var(k); }\n" % max(n, 1))
        f.write('ideal E = eliminate(J, pr); print("LOOP h"); print(E); if (E[1] != 0) { print(factorize(E[1])); }\nquit;\n')
    dim, g = _block(singular(solve, timeout=timeout), "LOOP")
    return dim, g, n


def systems_at(G, p, top, workdir, cases=True, arrows=True, loop=True, log=None, timeout=None, ucache=True):
    """The C program at the ideal over p and Singular on its scripts: {"p", "ideal", "zhu" (the C record), "polys": {type:
    coefficients (monic, constant first) or None (zero eliminant)}, "dims": {type: dimension of the Groebner basis}}."""
    if p >= 2 ** 31:
        raise ValueError("Singular needs p < 2^31")
    items = (["common"] + ["case:" + CASES[t] for t in ("1", "14", "7", "27")] if cases else []) + \
        (["arrows:1+7"] if arrows else []) + (["loopu:2,2"] if loop else [])
    z = run_zhu(G, p, top, items, workdir, ucache=ucache, log=log, timeout=timeout)
    polys, dims = {}, {}
    for c in z["cases"]:
        out = singular(c["script"], timeout=timeout)
        t = c["name"][1:]
        tag = "RANK" if t == "7" else "PENCIL"
        d, g = _block(out, tag)
        c["singular"] = {tg: _block(out, tg)[0] for tg in ("PENCIL", "MULT", "RANK")}
        c["eliminant"] = monic(poly_coeffs(g, p), p) if g else None
        if t != "27":                          # sigma_0 = 27 is decided by the loop model; its Cartan quotient is for zhu_h0 only
            polys[t], dims[t] = c["eliminant"], d
    for a in z.get("arrows", []):
        d, g = _block(singular(a["script"], timeout=timeout), "ARROWS")
        polys[a["shape"]], dims[a["shape"]] = (monic(poly_coeffs(g, p), p) if g else None), d
    if loop and z.get("loop"):
        d, g, n = _loop_poly(z["loop"]["script"], p, workdir, timeout=timeout)
        z["loop"]["variables_after_elimpart"] = n
        polys["27"], dims["27"] = (monic(poly_coeffs(g, p), p) if g else None), d
    for c in z["cases"]:                       # the functionals at the roots of the pencil (Proposition lowest weights (a))
        t = c["name"][1:]
        if t in ("1", "14") and c.get("eliminant"):
            c["roots"] = []
            for h, mult in roots_mod_p(c["eliminant"], p):
                k, one = pencil_kernel(c["pencil"], h, p)
                q = ratrec(h, p)
                c["roots"].append({"h": h, "h_rational": str(q) if q is not None else None, "multiplicity": mult, "kernel": k,
                                   "chi_one_nonzero": bool(one)})
    return {"p": p, "ideal": z["ideal"], "top": top, "zhu": z, "polys": polys, "dims": dims}


def zhu_h0_record(res):
    z = res["zhu"]
    by = {c["name"][1:]: c for c in z["cases"]}
    c1 = by["1"]

    def hs(c):
        return c.get("roots") if c["name"][1:] in ("1", "14") and c.get("eliminant") else None
    return {"source": "computed", "p": res["p"], "ideal": res["ideal"], "top": res["top"], "dim_E": z["dim_E"],
            # rank_I: O(U) + span{a * b, b of positive torus weight} as generated (the number of the paper and of the converted
            # record); rank_I_closed: that span closed under * with U[0]_1, U[0]_2 (the quotients are computed modulo the closed span)
            "rank_I": z["rank_common_products"], "rank_I_closed": z["rank_common"], "nu0": c1["nu0"], "quotient_dim": c1["dim"], "complement_weights": c1["complement_weights"],
            "one_in_ideal": c1["one_in_ideal"], "roots": c1.get("roots", []), "dim_U0": z["dim_U0"],
            "other_nu": [{"nu0": by[t]["nu0"], "dim": by[t]["dim"], "weights_of_the_complement": by[t]["complement_weights"],
                          "h": hs(by[t])} for t in ("7", "14", "27")]}


# ------------------------------------------------------------------------------------------------ the oracle
def python_oracle(G, p, r, top=3):
    """From exact products (G.prod) of exact representatives of U_n (raising words, n <= top), reduced at the ideal (p, r): dim U[0]_n,
    the rank of span{a o b : a in U_i, b in U_j of opposite torus weights, i >= 1, i + j <= top - 1} and the rank of
    span{a * b : b in U_j of positive torus weight (height order), i + j <= top}.  Independent of the C program."""
    import numpy as np
    from math import comb
    from . import modp
    from .c298_cert import _residue
    P = G.prod
    letters = [(1, x) for x in G.currents] + [(2, G.omega)] + [(3, y) for y in G.Y]
    W = {0: [(G.vacuum, (0, 0))]}

    def reduce_rows(vs):
        keys = sorted({k for v in vs for k in v.co})
        idx = {k: i for i, k in enumerate(keys)}
        M = np.zeros((len(vs), max(len(keys), 1)), dtype=np.uint64)
        for i, v in enumerate(vs):
            for k, co in v.co.items():
                M[i, idx[k]] = _residue(G.K, co, v.den, r, p)
        return M
    lw = [tuple(int(a) for a in G.vtorus(t)) for _, t in letters]
    for n in range(1, top + 1):
        cand = {}
        for (g, t), wt in zip(letters, lw):
            for k in range(n):
                m = g + k - n - 1
                if m > g - 2:
                    continue
                for v, w in W[k]:
                    tw = (wt[0] + w[0], wt[1] + w[1])
                    if n == top and tw != (0, 0):          # only U[0]_top is needed at the top weight
                        continue
                    x = P(t, m, v)
                    if not x.iszero():
                        cand.setdefault(tw, []).append(x)
        W[n] = []
        for tw, vs in cand.items():
            M = reduce_rows(vs)
            _, piv = modp.rref(np.ascontiguousarray(M.T), p)
            W[n] += [(vs[i], tw) for i in piv]
    dimU0 = [sum(1 for _, tw in W[n] if tw == (0, 0)) for n in range(top + 1)]

    def hpos(w):
        A, B = 2 * w[0] + 3 * w[1], w[0] + 2 * w[1]
        return A + B > 0 or (A + B == 0 and A > 0)

    def zhu(a, i, b, shift):            # shift 2: a o b; shift 1: a * b
        out = None
        for k in range(i + 1):
            x = P(a, k - shift, b).scale(comb(i, k))
            out = x if out is None else out + x
        return out
    circ, star = [], []
    for i in range(1, top):
        for j in range(0, top - i):
            for a, wa in W[i]:
                for b, wb in W[j]:
                    if (wa[0] + wb[0], wa[1] + wb[1]) == (0, 0):
                        circ.append(zhu(a, i, b, 2))
    for i in range(1, top):
        for j in range(1, top - i + 1):
            for a, wa in W[i]:
                for b, wb in W[j]:
                    if (wa[0] + wb[0], wa[1] + wb[1]) == (0, 0) and hpos(wb):
                        star.append(zhu(a, i, b, 1))

    def rk(vs):
        vs = [v for v in vs if not v.iszero()]
        return modp.rank(reduce_rows(vs), p) if vs else 0
    return {"dim_U0": dimU0, "rank_circ": rk(circ), "rank_circ_star": rk(circ + star)}


# ------------------------------------------------------------------------------------------------ the stages
def _systems(G_factory, p, top, cases, log=None):
    """systems_at in the stage's directory (full mode: logs/exotic/298/zhu_p<p>_t<top>/, with the cache of the U blocks), else in a
    temporary directory removed afterwards."""
    G = G_factory()
    u = stage.units()
    if u.active:
        return _strip(systems_at(G, p, top, os.path.join(os.path.dirname(u.dir), f"zhu_p{p}_t{top}"), cases=cases, log=log))
    with tempfile.TemporaryDirectory(prefix="c298_zhu_") as d:
        return _strip(systems_at(G, p, top, d, cases=cases, log=log, ucache=False))


def _strip(res):
    z = dict(res["zhu"])
    for c in z.get("cases", []):
        for k in ("script", "pencil"):
            c.pop(k, None)
    for a in z.get("arrows", []):
        a.pop("script", None)
    if z.get("loop"):
        z["loop"] = {k: v for k, v in z["loop"].items() if k not in ("script", "legend")}
    return dict(res, zhu=z)


_MEMO = {}


def p0_unit(G_factory, top, log=None):
    """The run at p_0 (both stages use it: a shared work unit in full mode, computed once per process otherwise)."""
    def fn():
        return _systems(G_factory, P0, top, True, log=log)
    if not stage.units().active:
        if top not in _MEMO:
            _MEMO[top] = fn()
        return _MEMO[top]
    return stage.unit(f"p{P0}_t{top}", fn, group=stage.group_name("zhu", top))


def st_zhu_h0(G_factory, params):
    res = p0_unit(G_factory, params["top"])
    rec = zhu_h0_record(res)
    if params["top"] < 6:
        rec["reduced"] = f"the quotients at TOP = {params['top']} (the record: TOP = 6)"
    return rec


def merge_zhu_h0(new, old):
    """promote: a full-run record keeps the reference of the smoke comparison (`top5`, the original run at TOP = 5) of the record it
    replaces."""
    if "top5" in old and "top5" not in new:
        new = dict(new, top5=old["top5"])
    return new


def compare_zhu_h0(smoke, full):
    """Smoke (TOP 5): the dimensions of U[0]_n (n <= 5) and the quotients of the record's TOP-5 run; full: the record itself."""
    if smoke["top"] == full["top"]:
        keys = ("dim_E", "rank_I", "quotient_dim", "complement_weights", "one_in_ideal")
        if any(smoke[k] != full[k] for k in keys):
            raise AssertionError("the Zhu quotient at nu = 0 differs from the record")
        if sorted((r["h_rational"], r["kernel"], r["chi_one_nonzero"]) for r in smoke["roots"]) != \
                sorted((r["h_rational"], r["kernel"], r["chi_one_nonzero"]) for r in full["roots"]):
            raise AssertionError("the roots at nu = 0 differ from the record")
        return
    ref = full.get("top5")
    if not ref or smoke["top"] != 5:
        raise AssertionError("no reference for this smoke run")
    if smoke["dim_U0"][:6] != full["dim_U0"][:6]:
        raise AssertionError(f"dim U[0]_n: {smoke['dim_U0']} against {full['dim_U0']}")
    got = {tuple(smoke["nu0"]): (smoke["quotient_dim"], smoke["complement_weights"])}
    got.update({tuple(o["nu0"]): (o["dim"], o["weights_of_the_complement"]) for o in smoke["other_nu"]})
    want = {tuple(o["nu0"]): (o["dim"], o["weights_of_the_complement"]) for o in ref["quotients"]}
    if got != want:
        raise AssertionError(f"the quotients at TOP 5 {got} differ from the record {want}")


def st_finite_systems(G_factory, params):
    """The polynomials E_{p,t}(h): the Cartan types at p_0 (from the run that st_zhu_h0 shares), the arrow and the loop model at
    every prime of params["primes"]."""
    top = params["top"]
    res0 = p0_unit(G_factory, top)
    at = {P0: res0}
    for p in params.get("primes", PRIMES):
        if p == P0:
            continue

        at[p] = stage.unit(f"p{p}_t{top}", lambda p=p: _systems(G_factory, p, top, False))
    systems = []
    for t, name in SYSTEMS:
        ps = [P0] if t in ("1", "14", "7") else [p for p in params.get("primes", PRIMES)]
        polys = []
        for p in ps:
            cf = at[p]["polys"].get(t)
            polys.append({"p": p, "coefficients": cf, "degree": None if cf is None else len(cf) - 1,
                          "groebner_dim": at[p]["dims"].get(t)})
        systems.append({"top_type": t, "system": name, "known_roots": KNOWN[t], "polynomials": polys})
    rec = {"source": "computed", "h_offset": "3/7", "n_max": 46750, "top": top, "systems": systems,
           "runs": {str(p): {k: v for k, v in at[p]["zhu"].items() if k not in ("cases",)} for p in at},
           # the shape of the shipped record: dim U[0]_n at p_0 and at every prime used (compare_finite_systems, check_finite_check)
           "dim_U0": at[P0]["zhu"]["dim_U0"], "dim_U0_by_prime": {str(p): at[p]["zhu"]["dim_U0"] for p in at}}
    if top < 6:
        rec["reduced"] = f"TOP = {top} (the record: TOP = 6)"
    return rec


def compare_finite_systems(smoke, full):
    """The smoke run (TOP 5 at p_0): the dimensions of U[0]_n agree with the record's, every system is consistent (1 not in the ideal),
    and every eliminant that is not zero vanishes at the known roots of its type (from fewer relations it may have more roots than
    the record's polynomial; at TOP = 5 the eliminants are zero: h is not determined there)."""
    from .c298_bounds import _ev, _rat_mod
    top = smoke["top"]
    for p, run in smoke["runs"].items():
        if run["dim_U0"][:top + 1] != full["dim_U0"][:top + 1]:
            raise AssertionError(f"dim U[0]_n at {p}: {run['dim_U0']} against {full['dim_U0']}")
    for s in smoke["systems"]:
        for P in s["polynomials"]:
            if P["groebner_dim"] is not None and P["groebner_dim"] < 0:
                raise AssertionError(f"type {s['top_type']} at {P['p']}: 1 lies in the ideal")
            cf = P["coefficients"]
            if cf is None:
                continue
            for r in s["known_roots"]:
                if _ev(cf, _rat_mod(r, P["p"]), P["p"]):
                    raise AssertionError(f"type {s['top_type']}: {r} is not a root modulo {P['p']}")
