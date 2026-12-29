"""
No. 359, step (9)(iv) of the certificate: the twelve pairs (beta, x) allowed by the quotients of Zhu's algebra all occur on lowest
spaces of P-modules inside the modules of the lattice algebra V_{Gamma_P}, of weight at most 35/24.

Gamma_P contains Gamma_4 + K (K = Gamma_7) with glue Z_21; Gamma_P^*/(Gamma_4 + K) -> K^*/K is a bijection, so every class mu of
K^*/K (252 classes) comes with one class b(mu) of Gamma_4^*/Gamma_4, fixed by (b, a) + (mu, mu_a) in Z for the glue vectors
(a, mu_a), and the twelve classes gamma of Gamma_P^*/Gamma_P are the cosets of the glue in K^*/K:
    V_{Gamma_P + gamma} = sum_{mu in gamma} V_{Gamma_4 + b(mu)} (x) V_{K + mu}.
T = (omega_C + omega_Ising)_(1) acts on the factor V_{K + mu} only and commutes with P; on the unitary modules V_{Gamma_P + gamma}
it is the zero mode of the Hermitian Virasoro vector omega_{Gamma_P} - omega_P, diagonalizable and non-negative, and for an
eigenvalue tau, ker(T - tau) in V_{Gamma_P + gamma} is a P-module graded by L_0 - tau.  Its lowest space is spanned by the
e^t (x) s, t a minimal vector of Gamma_4 + b(mu), s an eigenvector of T at level l of V_{K + mu}, with N = nu_b/2 + top_mu + l
minimal; with beta the lexicographically highest such t, omega_D acts on its beta-part by x = N - |beta|^2/2 - tau.

Computed modulo one prime ideal of K above p = 2097097: the characteristic polynomials of T on the levels 0..L of the 252 sectors
V_{K + mu} (reductions of the exact ones, so an eigenvalue occurs only where its reduction does; every polynomial splits over F_p);
for each gamma and each eigenvalue (a residue) the lowest occurrence (N, beta, x) -- an occurrence at a weight that a level beyond
L of another sector of gamma could undercut is discarded; and one pair hidden under a higher weight: a lowest space whose
highest-weight part is one-dimensional but whose part at the next lower weight with a non-zero quotient is larger than in a
reference space contains a summand with that lower weight as its highest weight.

    st_pairs(params) params {"p": 2097097, "lmax": 2, "gammas": None | number of classes gamma (smoke)}; one unit per sector
"""
import json
import time
from fractions import Fraction as F

import numpy as np

from . import stage
from .c359_alg import glue_classes, load
from .c359_ring import Ops, P0
from .c359_sector import Coset
from .sector import Sector, lattice_vectors


def _frac(v):
    return tuple(x - (x.numerator // x.denominator) for x in v)


def _rational(x, p, bound=4000):
    for d in range(1, bound):
        n = x * d % p
        if n < bound:
            return F(n, d)
        if p - n < bound:
            return F(n - p, d)
    return None


def _md(x, p):
    x = F(x)
    return x.numerator % p * pow(x.denominator % p, -1, p) % p


def _min_rep(G, shift):
    if not any(shift):
        return [F(0)] * len(G), F(0)
    b, found = F(0), []
    while not found:
        b += 1
        found = lattice_vectors(G, list(shift), b)
    v, q = min(found, key=lambda t: (t[1], t[0]))
    return [F(x) for x in v], F(q)


def setup():
    """The 21 classes of Gamma_4^*/Gamma_4 (minimal vectors), the 252 classes of K^*/K, the map b, the twelve classes gamma."""
    g = glue_classes()
    G4, GK = g["G4"], g["GK"]
    ip4 = lambda v, w: sum(F(v[i]) * G4[i][j] * F(w[j]) for i in range(4) for j in range(4))       # noqa: E731
    ipK = lambda v, w: sum(F(v[i]) * GK[i][j] * F(w[j]) for i in range(7) for j in range(7))       # noqa: E731
    glue = [(tuple(F(x) for x in c["a"]), tuple(F(x) for x in c["mu"])) for c in g["classes"]]
    cls4 = {}
    for a, mu in glue:
        nu = min(q for _, q in lattice_vectors(G4, list(a), F(4))) if any(a) else F(0)
        mins = [tuple(F(x) for x in v) for v, q in lattice_vectors(G4, list(a), nu) if q == nu] if any(a) else [tuple([F(0)] * 4)]
        cls4[_frac(a)] = {"nu": nu, "mins": mins}
    import flint
    Gi = flint.fmpq_mat(GK).inv()
    dual = [tuple(F(int(Gi[i, j].p), int(Gi[i, j].q)) for i in range(7)) for j in range(7)]
    seen, todo = {tuple([F(0)] * 7)}, [tuple([F(0)] * 7)]
    while todo:
        v = todo.pop()
        for d in dual:
            w = _frac(tuple(x + y for x, y in zip(v, d)))
            if w not in seen:
                seen.add(w)
                todo.append(w)
    classesK = sorted(seen)

    def bclass(mu):
        hits = [b for b in cls4 if all((ip4(b, a) + ipK(mu, m)).denominator == 1 for a, m in glue)]
        if len(hits) != 1:
            raise ArithmeticError("b(mu) is not unique")
        return hits[0]
    bmap = {mu: bclass(mu) for mu in classesK}
    glue_mu = [m for a, m in glue]
    gam = {}
    for mu in classesK:
        key = min(_frac(tuple(x + y for x, y in zip(mu, m))) for m in glue_mu)
        gam.setdefault(key, []).append(mu)
    return {"G4": G4, "GK": GK, "cls4": cls4, "classesK": classesK, "b": bmap, "gamma": gam, "ip4": ip4, "ipK": ipK}


def _spectrum(cs, VK, GK, mu, lmax, p):
    """The roots (residues) of the characteristic polynomials of T on the levels 0..lmax of V_{K + mu}, with multiplicities."""
    import flint
    rep, q = _min_rep(GK, mu)
    S = Sector(GK, shift=rep if any(rep) else None, lmax=lmax, maxosc=12, modulus=p)
    so = Ops(S, VK, p)
    omT = cs.omT % p
    levels = []
    for l in range(lmax + 1):
        n = so.size(l)
        if n == 0:
            levels.append({"size": 0, "roots": [], "not_split": 0})
            continue
        M = so.op(omT[None, :], 2, 1, l)[0].toarray() % p
        cp = flint.nmod_mat(n, n, M.ravel().tolist(), p).charpoly()
        roots, other = {}, 0
        for f_, e_ in cp.factor()[1]:
            if f_.degree() == 1:
                c0, c1 = [int(c) for c in f_.coeffs()]
                r = (-c0 * pow(c1, -1, p)) % p
                roots[r] = roots.get(r, 0) + int(e_)
            else:
                other += int(f_.degree()) * int(e_)
        levels.append({"size": n, "roots": sorted([r, m] for r, m in roots.items()), "not_split": other})
    return {"top": str(q / 2), "rep": [str(x) for x in rep], "levels": levels}


def _above(tops_rec, p):
    run = tops_rec["runs"][str(p)]["lex"]["results"]
    return {tuple(F(x) for x in r["beta"]): sorted(_md(v["omega_C"], p) for v in r["values"]) for r in run if r["dim"]}


def st_pairs(params, log=print, tops_rec=None):
    t0 = time.time()
    p, lmax = params.get("p", P0), params.get("lmax", 2)
    D = setup()
    cls4, gam, bmap, ip4 = D["cls4"], D["gamma"], D["b"], D["ip4"]
    cs = Coset(p)
    VK = Sector(D["GK"], lmax=2, maxosc=12, modulus=p)
    if VK.keys(2, ()) != cs.keys2:
        raise AssertionError("the key order of V_K,2 differs from that of the coset vectors")
    gkeys = sorted(gam)
    if params.get("gammas"):
        gkeys = gkeys[:params["gammas"]]
    group = f"c359_pairs_p{p}_l{lmax}"
    spectra = {}
    for g in gkeys:
        for mu in gam[g]:
            key = "mu_" + "_".join(str(x).replace("/", "o") for x in mu)
            spectra[mu] = stage.unit(key, lambda mu=mu: _spectrum(cs, VK, D["GK"], mu, lmax, p), group=group)
    log(f"   spectra of T on the levels <= {lmax} of {len(spectra)} sectors [{time.time() - t0:.0f} s]")
    nons = sum(lv["not_split"] for e in spectra.values() for lv in e["levels"])
    modules, pairs = [], {}
    for g in gkeys:
        occ = {}
        for mu in gam[g]:
            bc = bmap[mu]
            for l, lv in enumerate(spectra[mu]["levels"]):
                for tau, m in lv["roots"]:
                    occ.setdefault(tau, []).append((cls4[bc]["nu"] / 2 + F(spectra[mu]["top"]) + l, mu, l, bc, m))
        unseen = min(cls4[bmap[mu]]["nu"] / 2 + F(spectra[mu]["top"]) for mu in gam[g]) + lmax + 1
        for tau, lst in sorted(occ.items()):
            N = min(x[0] for x in lst)
            if N >= unseen:
                continue
            low = [x for x in lst if x[0] == N]
            beta = max(t for x in low for t in cls4[x[3]]["mins"])
            nb = ip4(beta, beta)
            xres = (_md(N - nb / 2, p) - tau) % p
            byc = {}
            for x in low:
                byc[x[3]] = byc.get(x[3], 0) + x[4]
            e = {"gamma": g, "tau": tau, "N": N, "beta": beta, "x": xres, "by_class": byc}
            modules.append(e)
            pairs.setdefault((beta, xres), []).append(e)
    above = _above(tops_rec, p) if tops_rec else {}
    four = sorted(above)
    clsof = {t: k for k, v in cls4.items() for t in v["mins"]}
    hidden = []
    for i in range(len(four) - 1):
        lo, hi = four[i], four[i + 1]
        groups = {}
        for e in modules:
            if e["beta"] == hi and e["by_class"].get(clsof[hi], 0) == 1:
                groups.setdefault(e["x"], []).append(e)
        for xh, es in groups.items():
            ref = min(es, key=lambda e: e["by_class"].get(clsof[lo], 0))
            l_ = ref["by_class"].get(clsof[lo], 0)
            wit = [e for e in es if e["by_class"].get(clsof[lo], 0) > l_]
            if not wit:
                continue
            w = min(wit, key=lambda e: e["N"])
            nb = ip4(lo, lo)
            xres = (_md(w["N"] - nb / 2, p) - w["tau"]) % p
            hidden.append({"beta": [str(x) for x in lo], "x": xres, "x_rational": str(_rational(xres, p)),
                           "under": [str(x) for x in hi], "N": str(w["N"]), "reference_d_lo": l_,
                           "witness_d_lo": w["by_class"][clsof[lo]], "witnesses": len(wit)})
            pairs.setdefault((lo, xres), []).append({"N": w["N"], "hidden": True})
    out_pairs = []
    for (bt, x), es in sorted(pairs.items()):
        xr = _rational(x, p)
        out_pairs.append({"beta": [str(v) for v in bt], "x": x, "x_rational": str(xr), "h": str(xr + ip4(bt, bt) / 2) if xr is not None else None,
                          "N_min": str(min(e["N"] for e in es)), "occurrences": len(es), "hidden": any(e.get("hidden") for e in es)})
    rec = {"source": "computed", "p": p, "lmax": lmax, "sectors": len(spectra), "gammas": len(gkeys), "not_split": nons,
           "lowest_spaces": len(modules), "pairs": out_pairs, "hidden": hidden,
           "level_sizes_max": max((lv["size"] for e in spectra.values() for lv in e["levels"]), default=0),
           "seconds": round(time.time() - t0, 1)}
    if above:
        found = {}
        for (bt, x) in pairs:
            found.setdefault(bt, set()).add(x)
        rec["all_pairs_are_roots_from_above"] = all(bt in above and xs <= set(above[bt]) for bt, xs in found.items())
        rec["roots_from_above"] = sum(len(v) for v in above.values())
        rec["roots_from_above_realized"] = sum(len(found.get(bt, set()) & set(xs)) for bt, xs in above.items())
        rec["largest_weight_of_a_realizing_space"] = str(max(min(e["N"] for e in pairs[(bt, x)]) for bt, xs in above.items()
                                                             for x in xs if (bt, x) in pairs)) if pairs else None
    return rec


def check_pairs(rec):
    assert rec["p"] == P0 and rec["not_split"] == 0
    if rec["gammas"] == 12:
        assert rec["sectors"] == 252 and len(rec["pairs"]) == 12 and rec["all_pairs_are_roots_from_above"]
        assert rec["roots_from_above"] == rec["roots_from_above_realized"] == 12
        assert F(rec["largest_weight_of_a_realizing_space"]) == F(35, 24)
        assert sum(1 for x in rec["pairs"] if x["hidden"]) == 1 and len(rec["hidden"]) == 1
    return True


def compare_pairs(smoke, full):
    """The pairs of the smoke run (fewer classes gamma) are pairs of the full run, at the same lowest weights."""
    fp = {(tuple(x["beta"]), x["x"]): x for x in full["pairs"]}
    return all((tuple(x["beta"]), x["x"]) in fp for x in smoke["pairs"] if not x["hidden"])
