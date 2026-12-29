"""Group S of the classification: the structure computations (paper, Section "Classification", subsection "Structure
computations").  Fourteen candidates: Nos. 78, 135, 198, 221, 305, 328, 368, 369, 375, 376, 454, 549, 578, 579.

Each argument has one template: a fixed ambient VOA U that contains every VOA V on the candidate (or a commutant of it),
a finite set of choices enumerated exactly (Virasoro vectors and Jacobi identities in small weight-two spaces, solved by
Groebner bases over Q), the count, and the hypotheses.  Every computation also finds the known VOA (positive control).
The shipped records data/classify/structure/<n>.json hold the expected outcome of each computation (the solution sets in
closed form and the reduced Groebner bases); the code recomputes them and compares.  What is computed, per argument:

  e7_twin   No. 135.  In the lattice VOA V_E7 (voaclass.classify.weight2): the sl2 of index 15 from its weighted Dynkin
            diagram (Jacobson-Morozov, exact), its centralizer s (dimension 3; the Sugawara vector of s has central
            charge 36/13, so s is the sl2 of index 24), x = the Cartan element of the first sl2; the x-neutral states of
            weight two killed by s_(m), m = 0, 1, 2 (U_2 of U = Com_{E7,1}(A1,24), its x-neutral part: dimension 5); the
            quasi-primary Virasoro vectors b of central charge 350/221 with b_(1) x = 0: the reduced lex Groebner basis
            over Q of b_(1) b = 2b, b_(3) b = c/2, L_1 b = 0, b_(1) x = 0, and its solutions: two, both rational, with
            kernel of b_(1) on the sl2 of index 15 of dimension 3 (b = omega_U - omega_A1,15, No. 136) and 1 (eigenvalue
            14/17 on the root vectors: No. 135).  The partner W = Com_{V_E8}(P), P = Ex(A1,1 x A1,15) the VOA of No. 136
            (`commutant_partner`): the double commutant of No. 133's specification is P (condition (D), certified), and the
            datum of P is computed exactly and is B08-00138, that of the candidate.
  a24_frame No. 578.  In V_E8: the sl3 of index 4 as the diagonal of four orthogonal regular A2 (shipped frame, every
            relation checked), its centralizer t2 (dimension 2), U_2 = the x-neutral part (x a coroot of sl3) of
            Com(sl3)_2 (dimension 18).  Stage 1: the Virasoro vectors b of central charge 25/26 in the quasi-primary,
            x-invariant part (dimension 8 = 4 neutral + charges +-1, +-2 under t2/t_x) with b_(1) x = 0, in five gauges of
            the torus (Groebner bases over Q(sqrt -3), w^2 + 3 = 0): one t2-orbit; none t2-invariant.  Stage 2: the
            Virasoro vectors a of central charge 7/10 in the quasi-primary part of Com(b)_2 (dimension 5 = 3 + charges
            +-6) with a_(1) x = (3/5) x, three gauges: one orbit.  The pair gives central charge 108/65 for a + b and the
            commutant's conformal vector of central charge 804/455.  The three lines of t2 that can carry x are permuted
            by an element exp(2 pi i v/3) of the torus of E8 centralizing sl3 (all v in (Z/3)^8 enumerated); the non-zero
            weights of t2 on U_2 have exactly three different kernels, the lines l0/l1 = 1, w, w^2 (w a cube root of unity;
            `t2_kernel_lines`, exact over Q(sqrt -3)), and x = y1 - y0 spans the first.  The partner W, the gluing of
            M(5,4) and M(13,12)_E6, has the datum B12-01261 (`glued_601_datum`: the product of the centralizers of the
            Ising parts, fusion rules from standard.gluing.factor, matched by fusion rules and twists).
  sp6_pair  No. 328.  The partner W = Com_{V_E8}(Ex(A1,36)) (`commutant_partner`: double commutant = the VOA of No. 329,
            certified, with its datum computed exactly: B11-00042).  The weight-two algebra of C3,1 = L_sp6(1, 0) inside V_A5 (sp6 = the fixed points of the diagram
            automorphism, dimension 21; L(1,0)_2 = span of x_(-1) y, x_(-2) 1: dimension 126): its products, form,
            sp6-action, the map u -> u_(1) on sp6.  Then: the six classes of directions x orthogonal to two independent
            weights of the quasi-primary space (scale-invariant spectra of ad x), the cubic for delta =
            charge^2 / 2(x, x) with its only rational root 36/35, the one direction with a weight of that value (the
            principal one, (x, x) = 70), the x-invariant quasi-primary Virasoro vectors b of central charge 252/185 with
            b_(1) x = 0 in four gauges (Groebner bases over Q: two solutions, kernels 3 and 1), and for the second the
            vector e of central charge 35/19 in Com(b)_2 (dimension 5) in closed form, with its checks.
  d4_commutant  No. 78 (and the reductions 375, 376, 549).  C = Com_V(D4,1) inside V_{sqrt2 A2}: (1) the commutant
            residue test with D4,1 (certified: voaclass.residue.certified, three weight-two forms of the dual
            representation) leaves one principal part, fermion multiplicity 1 in each C_a, continuing to the vacuum
            character 1, 0, 3, 4, 10, 16, ...; (2) in each fermion sector V_{M_a} (M_a = Z lambda_a + Z alpha_(a+1), Gram
            [[1, -1], [-1, 4]], a lattice vertex superalgebra with the kernel's cocycle; the embeddings W -> V_{M_a} are
            checked to be homomorphisms) the four-dimensional space of weight-3/2 primaries G_a and the conditions
            u_b(1) G_a in C G_a (u_b = G_b(0) G_b moved to sector a): every diagonal minor is a monomial times the quadric
            4 xp xm - yp ym; the 27 type assignments A (xp = xm = 0), B (yp = ym = 0), C (on the quadric) decided by
            Groebner bases: only AAA and CCC; CCC with the torus and the scalings fixed (G_1 = (1, 1, 2, 2), xp_2 = xp_3 =
            1): the reduced lex Groebner basis over Q, two solutions over Q(i, sqrt 7), each giving three Virasoro vectors
            t_a of central charge 7/10 with t_1 + t_2 + t_3 = (21/20) omega and t_b(1) G_a = (3/80) G_a; the two are
            exchanged by the lift of -1 composed with a character of L (exact); (3) the subalgebra generated by the t_a
            has dimensions 1, 0, 3, 4, 10, 16 through weight 5 (ranks modulo a prime: lower bounds), equal to char C, and
            Sym^2 h(-1) (type AAA) generates 12 > 10 states at weight 4.  381: 31 + 50 = 81 = dim e6 + dim sl2 and the
            characters of No. 375 are those of No. 78 times A1,1; 382: the semion reduction V x A1,1 + V_J x L(1) has the
            characters of No. 78; 549: the Fibonacci gluing V x G2,1 + V_tau x G2,1(7) has the characters of No. 78 (exact
            q-series on the 16 stored levels).
  d5_frame  No. 305.  (1) the weight-two forms of the dual representation fix the principal part of C = Com_V(D5,1): x =
            1, y = 2 (certified residue test); (2) the pairs of unitary central charges with sum 91/55; (3) the
            weights of L(21/22, 0) (half-integral: 7/2, 45/2; none of 3/2, 9/16, 9/10, 2/5, 77/80 mod 1); (4) the
            realized character of C = T(0) x [M(0) + M(8)] + T(3/2) x [M(7/2) + M(45/2)] begins 1, 0, 2, 2, 5, 7.
  e8_level_rank  No. 221.  V_E8 = sum_mu L_A4,2(mu) x PF5(phi(mu)) as an exact q-series identity, the vacuum row of the
            candidate = the five simple currents, and every self-dual solution of the weight-two count 455 = 324 + 1 +
            sum dim(mu) x_mu (x_mu bounded by the Virasoro primaries of the parafermion module) contains the two
            50-dimensional tops (the parafermion currents).
  subcategory_gluing  No. 579.  The invertible objects of the datum (one: the unit, exact from the fusion rules); the
            fusion subcategories of Rep(A1,3) and Rep(B2,1) and the invertible objects centralizing each; the commutant
            residue test with all modules of A1,3 (no surviving principal part has dim C_1 = 9) and of B2,1 (none); the
            datum of the commutant C, exactly (`commutant_datum_596`: Q = the centralizer of the Fibonacci object of twist
            2/5 in the candidate's record, Q x S^rev matched with B12-00631 by fusion rules and twists; Q has no invertible
            object but the unit); the candidates on B12-00631 (central charge 59/13, n_1 = 9) whose admissible current
            algebras contain A2,1 + u(1): only No. 459, classified with one VOA.
  mirror_gluing  No. 454.  The commutant residue test with F4,1 (exactly one admissible principal part, which continues
            to the characters of the candidate; its vacuum function 1 + q^2 + ... gives C'_2 = C omega, so the coset Virasoro
            vector of the diagonal A1,8 in A1,k1 x A1,k2 is omega: levels (3, 5) only); c(A1,8) + c(C') = 138/35; the datum
            of E_ij, R x Fib(2/5) with R the centralizer of the two Fibonacci objects of the candidate's record, is that of
            No. 45, by fusion rules and twists (`glued_datum_468`, exact); the datum of No. 45 has the spins of Fib(2/5) x
            PSU(2)_5 and No. 45 is the only candidate of that datum at this central charge; No. 45 is classified with one
            VOA (data/classifications.json).
  virasoro_searches  Nos. 198, 368, 369.  Every VOA is Com_U(e); the forced spectra (voaclass.classify.spectra) are computed
            here, with the admissible current algebras and, for No. 198, the residue test excluding B2,1 + u(1).  The
            enumeration of the tori, the polynomial systems and their solution are voaclass.classify.searches (minutes; one
            search about 80 min); here its record data/classify/structure/searches.json is read.

Quoted, not computed: the gluing principle and the determination of the category by the datum (voaclass.gluing.category); Dynkin's and Minchenko's classifications of sl2 / sl3
subalgebras (one class of each index used); the statements of the paper that reduce the classification to the enumerated
choices (QUOTED below, per argument).

    classify(index, identified=True) -> {"status", "n_voas", "why", "argument", "steps", "quoted", "seconds"}
    python -m voaclass.classify S
"""
import json
import os
import time
from fractions import Fraction as F
from functools import lru_cache

from . import weight2 as w2

ARGUMENTS = {135: "e7_twin", 578: "a24_frame", 328: "sp6_pair", 78: "d4_commutant", 375: "d4_commutant",
             376: "d4_commutant", 549: "d4_commutant", 305: "d5_frame", 221: "e8_level_rank", 579: "subcategory_gluing",
             454: "mirror_gluing", 198: "virasoro_searches", 368: "virasoro_searches",
             369: "virasoro_searches"}
CANDIDATES = tuple(sorted(ARGUMENTS))
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "classify",
                    "structure")

CARTAN = {
    "E7": [[2, 0, -1, 0, 0, 0, 0], [0, 2, 0, -1, 0, 0, 0], [-1, 0, 2, -1, 0, 0, 0], [0, -1, -1, 2, -1, 0, 0],
           [0, 0, 0, -1, 2, -1, 0], [0, 0, 0, 0, -1, 2, -1], [0, 0, 0, 0, 0, -1, 2]],
    "E8": [[2, 0, -1, 0, 0, 0, 0, 0], [0, 2, 0, -1, 0, 0, 0, 0], [-1, 0, 2, -1, 0, 0, 0, 0], [0, -1, -1, 2, -1, 0, 0, 0],
           [0, 0, 0, -1, 2, -1, 0, 0], [0, 0, 0, 0, -1, 2, -1, 0], [0, 0, 0, 0, 0, -1, 2, -1], [0, 0, 0, 0, 0, 0, -1, 2]],
    "A5": [[2, -1, 0, 0, 0], [-1, 2, -1, 0, 0], [0, -1, 2, -1, 0], [0, 0, -1, 2, -1], [0, 0, 0, -1, 2]],
}


def record(index):
    """The shipped record data/classify/structure/<n>.json."""
    with open(os.path.join(DATA, f"{index}.json")) as f:
        return json.load(f)


def _q(x):
    import sympy as sp
    x = F(x)
    return sp.Rational(x.numerator, x.denominator)


def _f(x):
    import sympy as sp
    x = sp.Rational(x)
    return F(int(x.p), int(x.q))


def _strs(xs):
    return [str(x) for x in xs]


# ---------------------------------------------------------------------------------------------------------------------
# a subspace of V_2 with currents: the data of the Virasoro-vector problems
# ---------------------------------------------------------------------------------------------------------------------

def frame_data(V, S, currents, sub_omega, action=True):
    """The weight-two data of the space S (a weight2.Space) with the currents (states of V_1): products P, form G, the
    action act[a][j] = coordinates of currents[a]_(0) u_j, T[i][a] = coordinates of u_i_(1) currents[a] in the currents,
    L1[i] = coordinates of omega_(2) u_i in the currents, omU = coordinates of omega - sub_omega (the conformal vector of
    the commutant)."""
    om = V.omega()
    keys = sorted({k for b in S.basis for k in b}, key=repr)
    L1 = []
    for u in S.basis:
        L1.append(w2.span_coords(currents, V.prod(om, 2, u)))
    T = [[w2.span_coords(currents, V.prod(u, 1, y)) for y in currents] for u in S.basis]
    act = [[S.coords(V.prod(y, 0, u)) for u in S.basis] for y in currents] if action else None
    kap = [[V.vac(V.prod(a, 1, b)) for b in currents] for a in currents]
    omU = S.coords(w2.add((1, om), (-1, sub_omega)))
    return {"P": S.P, "G": S.G, "T": T, "act": act, "L1": L1, "kap": kap, "omU": omU, "keys": len(keys)}


# ---------------------------------------------------------------------------------------------------------------------
# exact data of the partners and commutants (fusion rules and twists, matched with an Atlas record under a bijection)
# ---------------------------------------------------------------------------------------------------------------------

def commutant_partner(coset, model, index):
    """The partner W = Com_{V_E8}(P) of Nos. 135 and 328, built from exactly known algebras: `coset` is the candidate whose
    specification embeds the affine algebra of P in E8 (No. 133, resp. 327), `model` the candidate whose construction is P
    (No. 136 = Ex(A1,1 x A1,15), resp. 329 = Ex(A1,36)).  Checked: the double commutant named by `coset`'s specification is
    the presentation of P (same blocks and simple currents); condition (D) of the commutant construction holds (its
    multiplicity spaces, N1-N3, through `commutants.verify(coset)`), so Com(W) = P; the double commutant has the conjugate
    datum of `coset`'s record (`commutants.certify(coset)`); and the datum of P is computed exactly and is the record of
    No. `index` (`modular.match(model)`: fusion rules and twists under a bijection, S from the balancing equation).  So Rep W
    = (Rep P)^rev (Hypothesis commutant for W) and no list of modular data is used."""
    from .. import commutants, data, identify
    from ..standard import modular

    def norm(gens):
        return sorted(tuple(tuple(int(x) for x in lab) for lab in g) for g in gens)
    sub = commutants.subalgebra(identify.identification(coset)["spec"])
    pres = modular.presentation(identify.identification(model)["spec"])
    same = pres is not None and list(sub["blocks"]) == list(pres[0]) and norm(sub["generators"]) == norm(pres[1])
    ver = commutants.verify(coset)
    cert = commutants.certify(coset)
    match = modular.match(model)
    atlas = data.candidate(index)["atlas_id"]
    out = {"P": {"blocks": list(sub["blocks"]), "generators": norm(sub["generators"]), "candidate": model},
           "double_commutant_is_P": bool(same), "condition_D": bool(ver["identified"]),
           "double_commutant_certified": bool(cert.get("certified")), "P_datum_exact": match is not None,
           "P_on_datum": data.candidate(model)["atlas_id"], "datum": atlas}
    out["ok"] = bool(same and ver["identified"] and cert.get("certified") and match is not None
                     and data.candidate(model)["atlas_id"] == atlas)
    return out


def _twists(d):
    return [F(x) % 1 for x in d["spins"]]


def _centralizer(N, h, S):
    """The objects x with trivial double braiding with every y in S: theta_z = theta_x theta_y for every z in x y (exact)."""
    r = len(h)
    return [x for x in range(r) if all((h[z] - h[x] - h[y]) % 1 == 0 for y in S for z in range(r) if N[x][y][z])]


def _fibonacci_objects(N):
    """The objects t != 1 with t x t = 1 + t."""
    r = len(N)
    return [t for t in range(1, r) if [N[t][t][k] for k in range(r)] == [int(k in (0, t)) for k in range(r)]]


def _product(NA, hA, QA, NB, hB, QB):
    """{"h", "fusion"} of the Deligne product of the fusion subcategories QA (of A) and QB (of B), objects (a, b)."""
    objs = [(a, b) for a in QA for b in QB]
    fus = [[[NA[a][a2][a3] * NB[b][b2][b3] for (a3, b3) in objs] for (a2, b2) in objs] for (a, b) in objs]
    return {"h": [hA[a] + hB[b] for a, b in objs], "fusion": fus}


def _closed(N, Q):
    return all(not N[a][b][c] or c in Q for a in Q for b in Q for c in range(len(N)))


Z2_FUSION = [[[int((a + b) % 2 == c) for c in range(2)] for b in range(2)] for a in range(2)]
FIB_FUSION = [[[{(0, 0): [1, 0], (0, 1): [0, 1], (1, 0): [0, 1], (1, 1): [1, 1]}[(a, b)][c] for c in range(2)] for b in range(2)]
              for a in range(2)]


def glued_601_datum():
    """The datum of the gluing W of M(5,4) and M(13,12)_E6 along their parts of Ising type (No. 578's partner, the VOA of
    No. 584): by (I4)(a) Rep W is the product of the centralizers of the two Ising parts.  The fusion rules of both factors are
    computed by `standard.gluing.factor` (Verlinde formula; E6 block sums of Cardy's matrix), the twists exactly; the product
    is matched with B12-01261 by fusion rules and twists (`modular.record_bijection`), and its conjugate with the datum of No.
    595.  Every Ising pair with opposite twists is tried; all must give the record."""
    from .. import data
    from ..standard import gluing as G, modular
    DA, DB = (G.factor(s, 2) for s in G.GLUINGS[584])
    pairs = []
    for CA, TA in G.subcategories(DA):
        for CB, TB in G.subcategories(DB):
            if len(CA) != 3 or len(CB) != 3 or any((DA[1][x] + DB[1][y]).denominator != 1 for x, y in zip(CA, CB)):
                continue
            QA, QB = TA[0], TB[0]
            V = _product(DA[3], DA[1], QA, DB[3], DB[1], QB)
            Vc = {"h": [-x for x in V["h"]], "fusion": V["fusion"]}
            pairs.append({"ising_A": [str(DA[1][x]) for x in CA], "ising_B": [str(DB[1][y]) for y in CB],
                          "closed": _closed(DA[3], QA) and _closed(DB[3], QB), "rank": len(V["h"]),
                          "B12-01261": modular.record_bijection(V, "B12-01261"),
                          "conjugate": modular.record_bijection(Vc, data.candidate(578)["atlas_id"])})
    out = {"c_W": str(DA[0] + DB[0]), "pairs": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()} for p in pairs],
           "datum_578": data.candidate(578)["atlas_id"]}
    out["ok"] = bool(pairs and DA[0] + DB[0] == F(108, 65) and out["datum_578"] == "B12-01214"
                     and all(p["closed"] and p["rank"] == 12 and p["B12-01261"] is not None and p["conjugate"] is not None
                             for p in pairs))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# No. 135: the E7 twin
# ---------------------------------------------------------------------------------------------------------------------

def e7_twin(index=135):
    import sympy as sp
    rec = record(index)
    V = w2.Lattice(CARTAN["E7"], lmax=2)
    e, h, f, x = w2.sl2_triple(V, rec["labels_index_15"])
    s = w2.centralizer(V, [e, f])
    om_s = V.sugawara(s, 24, 2)
    c_s = 2 * V.vac(V.prod(om_s, 3, om_s))
    s15_cent = w2.centralizer(V, s)                          # the centralizer of s: the sl2 of index 15 again
    basis, n_neutral = w2.neutral_commutant(V, s, x)
    S = w2.Space(V, basis)
    cur = [V.current(x), e, f]
    D = frame_data(V, S, cur, om_s, action=False)
    d = S.d
    t = sp.symbols("t0:%d" % d)
    lin = [sum(_q(D["L1"][i][a]) * t[i] for i in range(d)) for a in range(3)]
    lin += [sum(_q(D["T"][i][0][a]) * t[i] for i in range(d)) for a in range(3)]
    quad = [sum(_q(D["P"][i][j][k]) * t[i] * t[j] for i in range(d) for j in range(d)) - 2 * t[k] for k in range(d)]
    frm = sum(_q(D["G"][i][j]) * t[i] * t[j] for i in range(d) for j in range(d)) - _q(rec["c_b"]) / 2
    eqs = [sp.expand(q) for q in lin + quad + [frm]]
    eqs = [q for q in eqs if q != 0]
    gb = sp.groebner(eqs, *t, order="lex", domain="QQ")
    sols = []
    for sol in sp.solve(gb.exprs, t, dict=True):
        v = [sol.get(ti, ti) for ti in t]
        rational = all(sp.Rational(x_).is_rational for x_ in v) if all(x_.is_number for x_ in v) else False
        Tb = sp.Matrix(3, 3, lambda r_, a: sum(_q(D["T"][i][a][r_]) * v[i] for i in range(d)))
        sols.append({"b": _strs(v), "rational": rational, "kernel": 3 - Tb.rank(),
                     "spectrum": {str(k): int(m) for k, m in sorted(Tb.eigenvals().items(), key=lambda kv: str(kv[0]))}})
    om15 = V.sugawara([e, V.current(x), f], 15, 2)           # the Sugawara vector of the sl2 of index 15
    b_known = [str(v) for v in S.coords(w2.add((1, V.omega()), (-1, om_s), (-1, om15)))]
    shipped = rec["solutions"]
    # every shipped solution satisfies the equations (exactly)
    sat = all(all(sp.expand(q.subs(dict(zip(t, [sp.Rational(y) for y in so["b"]])))) == 0 for q in eqs) for so in shipped)
    ok = (len(s) == 3 and c_s == F(36, 13) and len(s15_cent) == 3 and n_neutral == rec["neutral_states"] and d == 5
          and [str(g) for g in gb.exprs] == rec["groebner"] and sat
          and sorted(map(json.dumps, sols)) == sorted(map(json.dumps, shipped))
          and sorted(so["kernel"] for so in sols) == [1, 3] and all(so["rational"] for so in sols)
          and {"0": 1, "14/17": 2} in [so["spectrum"] for so in sols]
          and [so["kernel"] for so in sols if so["b"] == b_known] == [3])
    partner = commutant_partner(133, 136, index)
    return {"x": _strs(x), "centralizer_dim": len(s), "c_sugawara": str(c_s), "neutral_states": n_neutral, "dim": d,
            "omega_U": _strs(D["omU"]), "c_U": str(2 * sum(D["omU"][i] * D["G"][i][j] * D["omU"][j]
                                                         for i in range(d) for j in range(d))),
            "groebner": [str(g) for g in gb.exprs], "solutions": sols, "shipped_satisfy": sat,
            "omega_U_minus_omega_A1,15": b_known, "partner": partner, "ok": bool(ok and partner["ok"])}


# ---------------------------------------------------------------------------------------------------------------------
# No. 578: the frame (a, b) in Com_{V_E8}(A2,4)
# ---------------------------------------------------------------------------------------------------------------------

def _a24_algebra(rec):
    V = w2.Lattice(CARTAN["E8"], lmax=2)
    es, hs, fs, cor = w2.diagonal_chevalley(V, rec["frame"], [[2, -1], [-1, 2]])
    sl3 = w2.generated(V, es + fs)
    cent = w2.centralizer(V, sl3)
    # t2 is spanned by two isotropic currents y0, y1; the sign of y0 is chosen with (y0, y1) < 0, so that x = y1 - y0
    # has positive norm (a rational current with real charges)
    k01 = V.vac(V.prod(cent[0], 1, cent[1]))
    if V.vac(V.prod(cent[0], 1, cent[0])) or V.vac(V.prod(cent[1], 1, cent[1])) or not k01:
        raise ArithmeticError("t2 is not spanned by two isotropic currents")
    if k01 > 0:
        cent = [w2.add((-1, cent[0])), cent[1]]
    U2, n_neutral = w2.neutral_commutant(V, sl3, cor[0])
    S = w2.Space(V, U2)
    om_h = V.sugawara(sl3, 4, 3)
    D = frame_data(V, S, cent, om_h)
    return V, sl3, cent, cor, S, D, n_neutral


def _rotations(V, sl3, cent):
    """The actions (k0, k1) on the two currents of t2 of the torus elements exp(2 pi i v / 3), v in (Z/3)^8, that fix
    sl3 (all momenta in the support of the sl3 basis have (beta, v) = 0 mod 3) and act on each current by one cube root
    of unity."""
    import itertools
    sup = sorted({k[0] for y in sl3 for k in y if any(k[0])})
    Y = [sorted({k[0] for k in y if any(k[0])}) for y in cent]
    G, r = V.G, V.r
    ip = lambda a, v: sum(a[i] * G[i][j] * v[j] for i in range(r) for j in range(r))          # noqa: E731
    acts = set()
    for v in itertools.product(range(3), repeat=r):
        if all(ip(b, v) % 3 == 0 for b in sup):
            ks = [{ip(g, v) % 3 for g in y} for y in Y]
            if all(len(k) == 1 for k in ks):
                acts.add(tuple(k.pop() for k in ks))
    return sorted(acts)


def t2_kernel_lines(A):
    """The kernels in t2 of the non-zero weights of t2 on U_2 (No. 578): A = the action matrices of the isotropic currents y0,
    y1 (commuting, exact).  A joint eigenvector v of A0 + 3 A1 (checked to be one of A0 and A1, eigenvalues l0, l1 in
    Q(sqrt -3)) has the kernel {s0 y0 + s1 y1 : s0 l0 + s1 l1 = 0}, a line given by the ratio l0 / l1.  Returns the distinct
    ratios (as strings), whether each is a cube root of unity (the lines are permuted by the cube roots that the rotations of
    `_rotations` apply to y0, y1) and whether the line of x = y1 - y0 (ratio 1) is among them."""
    import sympy as sp
    M = A[0] + 3 * A[1]
    ratios, joint = [], True
    for ev, _, vecs in M.eigenvects():
        for v in vecs:
            k = next(i for i in range(v.shape[0]) if v[i] != 0)
            lam = [sp.simplify((A[a] * v)[k] / v[k]) for a in range(2)]
            joint = joint and all(sp.simplify(e) == 0 for a in range(2) for e in (A[a] * v - lam[a] * v))
            if lam == [0, 0]:
                continue
            r = sp.oo if lam[1] == 0 else sp.simplify(lam[0] / lam[1])
            if not any(r == q or (r != sp.oo and q != sp.oo and sp.simplify(r - q) == 0) for q in ratios):
                ratios.append(r)
    cube = all(r != sp.oo and sp.simplify(sp.expand(r ** 3)) == 1 for r in ratios)
    return {"joint_eigenvectors": joint, "lines": [str(r) for r in ratios], "cube_roots_of_unity": cube,
            "x_line": any(r != sp.oo and sp.simplify(r - 1) == 0 for r in ratios)}


def a24_frame(index=578):
    import sympy as sp
    rec = record(index)
    V, sl3, cent, cor, S, D, n_neutral = _a24_algebra(rec)
    R = _q
    n = S.d
    P = [[[R(c) for c in D["P"][i][j]] for j in range(n)] for i in range(n)]
    G = sp.Matrix(n, n, lambda i, j: R(D["G"][i][j]))
    A = [sp.Matrix(n, n, lambda i, j: R(D["act"][a][j][i])) for a in range(2)]
    T = [[[R(c) for c in D["T"][i][a]] for a in range(2)] for i in range(n)]
    L1 = sp.Matrix(2, n, lambda a, i: R(D["L1"][i][a]))
    omU = sp.Matrix([R(c) for c in D["omU"]])
    w = sp.symbols("w")
    out = {"dim_U2": n, "neutral_states": n_neutral, "centralizer_dim": len(cent), "sl3_dim": len(sl3),
           "coroots": cor, "c_U": str(2 * (omU.T * G * omU)[0]), "kappa_t2": [_strs(r) for r in D["kap"]]}

    def mul(u, v):
        res = [0] * n
        for i in range(n):
            if u[i] == 0:
                continue
            for j in range(n):
                if v[j] == 0:
                    continue
                for k in range(n):
                    if P[i][j][k] != 0:
                        res[k] += u[i] * v[j] * P[i][j][k]
        return [sp.expand(e) for e in res]

    def mul_matrix(u):
        M = sp.zeros(n, n)
        for i in range(n):
            if u[i] != 0:
                for j in range(n):
                    for k in range(n):
                        if P[i][j][k] != 0:
                            M[k, j] += u[i] * P[i][j][k]
        return M

    form = lambda u, v: sp.expand((sp.Matrix(u).T * G * sp.Matrix(v))[0])                      # noqa: E731
    Tmat = lambda u: sp.Matrix(2, 2, lambda c, a: sp.expand(sum(u[i] * T[i][a][c] for i in range(n))))   # noqa: E731
    red = lambda e: sp.rem(sp.expand(e), w ** 2 + 3, w)                                         # noqa: E731
    # the weights of t2 on U_2: y0 + y1 has eigenvalues 0, +-2 sqrt -3, +-4 sqrt -3 on the x-invariant part, x = y1 - y0
    X = A[1] - A[0]
    Msum = A[0] + A[1]
    out["charpoly_y0+y1"] = str(sp.factor(Msum.charpoly().as_expr()))
    out["kernels"] = t2_kernel_lines(A)                     # the weights of t2 on U_2 leave three lines
    out["partner"] = glued_601_datum()                      # W, from M(5,4) and M(13,12)_E6: the datum B12-01261, exactly
    out["charpoly_y1-y0"] = str(sp.factor(X.charpoly().as_expr()))
    out["rotations"] = [list(a) for a in _rotations(V, sl3, cent)]
    xv = sp.Matrix([-1, 1])
    # stage 1
    K = sp.Matrix.hstack(*sp.Matrix.vstack(X, L1).nullspace())
    gram = (K.T * K).inv() * K.T
    Mr = gram * Msum * K
    Z = [K * v for v in Mr.nullspace()]
    P1 = [K * v for v in (Mr ** 2 + 12 * sp.eye(K.shape[1])).nullspace()]
    P2 = [K * v for v in (Mr ** 2 + 48 * sp.eye(K.shape[1])).nullspace()]
    out["stage1_dims"] = {"x_invariant_qp": K.shape[1], "zero": len(Z), "charge1": len(P1), "charge2": len(P2)}
    if (K.shape[1], len(Z), len(P1), len(P2)) != (8, 4, 2, 2):
        return {**out, "ok": False, "error": "stage 1: unexpected dimensions"}
    a1, a2 = P1[0], P2[0]
    v1p, v1m = Msum * a1 + 2 * w * a1, Msum * a1 - 2 * w * a1
    v2p, v2m = Msum * a2 + 4 * w * a2, Msum * a2 - 4 * w * a2
    zs = list(sp.symbols("z0:%d" % len(Z)))
    p1, m1, p2, m2 = sp.symbols("p1 m1 p2 m2")
    allv = zs + [p1, m1, p2, m2]
    bvecs = Z + [v1p, v1m, v2p, v2m]
    out["stage1"] = {}
    sols_b = []
    for name, gauge in [("p1=1", {p1: 1}), ("p1=0,m1=1", {p1: 0, m1: 1}), ("p1=m1=0,p2=1", {p1: 0, m1: 0, p2: 1}),
                        ("p1=m1=p2=0,m2=1", {p1: 0, m1: 0, p2: 0, m2: 1}),
                        ("T2-invariant", {p1: 0, m1: 0, p2: 0, m2: 0})]:
        vals = [gauge.get(s_, s_) for s_ in allv]
        b = [sp.expand(sum(c * v[i] for c, v in zip(vals, bvecs))) for i in range(n)]
        bb = mul(b, b)
        eqs = [red(bb[k] - 2 * b[k]) for k in range(n)] + [red(form(b, b) - sp.Rational(25, 52))]
        eqs += [red(e) for e in Tmat(b) * xv]
        vs = [s_ for s_ in allv if s_ not in gauge]
        gb = sp.groebner([e for e in eqs if e != 0] + [w ** 2 + 3], *vs, w, order="lex", domain="QQ")
        found = sp.solve([g for g in gb.exprs if g != w ** 2 + 3], vs, dict=True) if gb.exprs != [1] else []
        out["stage1"][name] = {"groebner": [str(g) for g in gb.exprs], "solutions": len(found)}
        for s_ in found:
            val = dict(gauge)
            val.update(s_)
            sols_b.append(val)
    # every t2-invariant Virasoro vector of central charge 25/26 (no condition on the kernel): none
    b = [sp.expand(sum(c * v[i] for c, v in zip(zs, Z))) for i in range(n)]
    bb = mul(b, b)
    gb = sp.groebner([e for e in [sp.expand(bb[k] - 2 * b[k]) for k in range(n)] + [form(b, b) - sp.Rational(25, 52)]
                      if e != 0], *zs, order="lex", domain="QQ")
    out["T2_invariant_b"] = [str(g) for g in gb.exprs]
    if len(sols_b) != 1 or gb.exprs != [1]:
        return {**out, "ok": False, "error": "stage 1: %d solutions" % len(sols_b)}
    s_ = sols_b[0]
    tt = sp.sqrt(s_[m1] / s_[p1])                           # the symmetric gauge: b rational
    if not (tt.is_rational and s_[p2] * tt ** 2 == s_[m2] / tt ** 2):
        return {**out, "ok": False, "error": "stage 1: no rational gauge"}
    b = sp.zeros(n, 1)
    for z, zv in zip(zs, Z):
        b += s_[z] * zv
    b += 2 * tt * s_[p1] * (Msum * a1) + 2 * tt ** 2 * s_[p2] * (Msum * a2)
    Bm = mul_matrix(b)
    Tb = Tmat(b)
    out["b"] = {"coords": _strs(b), "virasoro": Bm * b == 2 * b, "c": str(2 * form(b, b)),
                "T_on_t2": {str(k): int(m) for k, m in Tb.eigenvals().items()}, "b_x": Tb * xv == sp.zeros(2, 1)}
    # stage 2
    Pb = sp.Matrix.hstack(*Bm.nullspace())
    Q = sp.Matrix.hstack(*[Pb * v for v in (L1 * Pb).nullspace()])
    gq = (Q.T * Q).inv() * Q.T
    Xq = gq * X * Q
    charges = {int(k): [Q * v for v in vecs] for k, _, vecs in Xq.eigenvects()}
    q0 = max(charges)
    out["stage2_dims"] = {"Com_b_2": Pb.shape[1], "quasi_primary": Q.shape[1],
                          "charges": {str(k): len(v) for k, v in sorted(charges.items())}}
    if sorted(charges) != [-q0, 0, q0] or len(charges[q0]) != 1 or len(charges[-q0]) != 1:
        return {**out, "ok": False, "error": "stage 2: unexpected charges"}
    N = charges[0]
    ts = list(sp.symbols("t0:%d" % len(N)))
    gp, gm = sp.symbols("gp gm")
    avecs = N + [charges[q0][0], charges[-q0][0]]
    out["stage2"] = {}
    sols_a = []
    for name, gauge in [("gp=1", {gp: 1}), ("gp=0,gm=1", {gp: 0, gm: 1}), ("neutral", {gp: 0, gm: 0})]:
        vals = [gauge.get(v, v) for v in ts + [gp, gm]]
        a = [sp.expand(sum(c * v[i] for c, v in zip(vals, avecs))) for i in range(n)]
        aa = mul(a, a)
        eqs = [sp.expand(aa[k] - 2 * a[k]) for k in range(n)] + [sp.expand(form(a, a) - sp.Rational(7, 20))]
        eqs += list((Tmat(a) * xv - sp.Rational(3, 5) * xv).applyfunc(sp.expand))
        vs = [v for v in ts + [gp, gm] if v not in gauge]
        gb = sp.groebner([e for e in eqs if e != 0], *vs, order="lex", domain="QQ")
        found = sp.solve(gb.exprs, vs, dict=True) if gb.exprs != [1] else []
        out["stage2"][name] = {"groebner": [str(g) for g in gb.exprs], "solutions": len(found)}
        for sa in found:
            val = dict(gauge)
            val.update(sa)
            sols_a.append(sp.Matrix([sum(val[v] * vec[i] for v, vec in zip(ts + [gp, gm], avecs)) for i in range(n)]))
    out["n_pairs"] = len(sols_a)
    pairs = []
    for a in sols_a:
        e = omU - a - b
        wv = a + b
        pairs.append({"a": _strs(a), "a_virasoro": mul_matrix(a) * a == 2 * a, "c_a": str(2 * form(a, a)),
                      "a_b_commute": mul_matrix(a) * b == sp.zeros(n, 1) and Bm * a == sp.zeros(n, 1),
                      "c_W": str(2 * form(wv, wv)), "e_virasoro": mul_matrix(e) * e == 2 * e, "c_e": str(2 * form(e, e))})
    out["pairs"] = pairs
    exp = rec.get("expected") or {}
    out["ok"] = bool(
        out["n_pairs"] == 1 and [1, 2] in out["rotations"] and out["b"]["virasoro"] and out["b"]["b_x"]
        and out["kernels"]["joint_eigenvectors"] and len(out["kernels"]["lines"]) == 3 and out["kernels"]["cube_roots_of_unity"]
        and out["kernels"]["x_line"] and out["partner"]["ok"]
        and out["b"]["c"] == "25/26" and pairs[0]["a_virasoro"] and pairs[0]["a_b_commute"] and pairs[0]["c_W"] == "108/65"
        and pairs[0]["e_virasoro"] and pairs[0]["c_e"] == "804/455" and n == 18 and len(cent) == 2
        and {k: v["solutions"] for k, v in out["stage1"].items()} == exp.get("stage1_solutions")
        and {k: v["solutions"] for k, v in out["stage2"].items()} == exp.get("stage2_solutions")
        and out["b"]["coords"] == exp.get("b") and pairs[0]["a"] == exp.get("a")
        and {k: v["groebner"] for k, v in out["stage1"].items()} == exp.get("stage1_groebner")
        and {k: v["groebner"] for k, v in out["stage2"].items()} == exp.get("stage2_groebner"))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# No. 328: dual pairs in C3,1 = L_sp6(1, 0) inside V_A5
# ---------------------------------------------------------------------------------------------------------------------

C_E, C_A, C_B = F(35, 19), F(700, 703), F(252, 185)


class Griess:
    """The weight-two algebra of C3,1 = L_sp6(1, 0) inside V_A5, exactly.  sp6 = the fixed points of the diagram
    automorphism of sl6: generated by e^a1 + e^a5, e^a2 + e^a4, e^a3 and the negatives (dimension 21 checked); its
    basis x_0, x_1, x_2 = the currents (a1 + a5), (a2 + a4), a3, then the root vectors.  L(1,0)_2 = the span of
    x_(-1) y and x_(-2) 1 in (V_A5)_2 (null vectors are automatic inside V_A5): a reduced echelon basis u_i (126).

      bracket[a][b], form1[a][b]   coordinates of [x_a, x_b], the form (x_a, x_b) (level 1)
      prod1[i][j], prod3[i][j]     coordinates of u_i_(1) u_j (checked to lie in the space), the scalar u_i_(3) u_j
      act0[a][i]                   coordinates of x_a_(0) u_i
      T[i][a], L1[i]               coordinates of u_i_(1) x_a and omega_(2) u_i in the basis x
      omega                        the Sugawara vector (level 1, h^v = 4)
      wt[i]                        the weight of u_i under (x_0, x_1, x_2) (each u_i is a weight vector, checked)
    Vectors are sparse dicts {index: Fraction}, as in the analysis below."""

    def __init__(self):
        import flint
        V = w2.Lattice(CARTAN["A5"], lmax=2)
        self.V = V
        u = lambda i, s_=1: tuple(s_ * int(j == i) for j in range(5))                      # noqa: E731
        gens = [w2.add((1, V.exp(u(0))), (1, V.exp(u(4)))), w2.add((1, V.exp(u(1))), (1, V.exp(u(3)))), V.exp(u(2))]
        gens += [w2.add((1, V.exp(u(0, -1))), (1, V.exp(u(4, -1)))), w2.add((1, V.exp(u(1, -1))), (1, V.exp(u(3, -1)))),
                 V.exp(u(2, -1))]
        gen = w2.generated(V, gens)
        self.H = [[1, 0, 0, 0, 1], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0]]
        xs = [V.current(h) for h in self.H]
        for g in gen:                                       # complete the Cartan to a basis of the generated algebra
            try:
                w2.Basis(xs + [g])
                xs.append(g)
            except ArithmeticError:
                pass
        self.n = len(xs)
        if self.n != 21 or len(gen) != 21:
            raise ArithmeticError("the fixed points are not sp6")
        self.xs = xs
        XB = w2.Basis(xs)
        k1, k2 = V.keys(1), V.keys(2)
        i2 = {k: i for i, k in enumerate(k2)}
        vac = V.vacuum()
        span = [V.prod(x, -2, vac) for x in xs] + [V.prod(xs[a], -1, xs[b]) for a in range(21) for b in range(21)]
        M = flint.fmpq_mat(len(span), len(k2))
        for r_, v in enumerate(span):
            for k, c in v.items():
                M[r_, i2[k]] = w2._fq(c)
        R, rank = M.rref()
        self.N = rank
        piv = [next(j for j in range(len(k2)) if R[i, j] != 0) for i in range(rank)]
        U = flint.fmpq_mat(len(k2), rank)                   # columns: the basis u_i
        for i in range(rank):
            for j in range(len(k2)):
                if R[i, j] != 0:
                    U[j, i] = R[i, j]
        us = [{k2[j]: w2._tf(R[i, j]) for j in range(len(k2)) if R[i, j] != 0} for i in range(rank)]
        self.us = us

        def coords_cols(P):
            """coordinates of the columns of P (states of weight two over k2) in the basis u, checked."""
            C = flint.fmpq_mat(rank, P.ncols(), [P[p, j] for p in piv for j in range(P.ncols())])
            if U * C != P:
                raise ArithmeticError("a product leaves the weight-two space of C3,1")
            return [{i: w2._tf(C[i, j]) for i in range(rank) if C[i, j] != 0} for j in range(P.ncols())]

        X1 = flint.fmpq_mat(len(k1), 21)
        i1 = {k: i for i, k in enumerate(k1)}
        for a, x in enumerate(xs):
            for k, c in x.items():
                X1[i1[k], a] = w2._fq(c)
        xp = XB.piv
        xpi = [i1[k] for k in xp]

        def coords_x(P):
            C = (flint.fmpq_mat(P.ncols(), 21, [P[p, j] for j in range(P.ncols()) for p in xpi]) * XB.Ainv).transpose()
            if X1 * C != P:
                raise ArithmeticError("a weight-one state is not in sp6")
            return [{a: w2._tf(C[a, j]) for a in range(21) if C[a, j] != 0} for j in range(P.ncols())]

        self.form1 = [[V.vac(V.prod(xs[a], 1, xs[b])) for b in range(21)] for a in range(21)]
        self.bracket = [coords_x(V.op_matrix(xs[a], 0, k1) * X1) for a in range(21)]
        self.prod1, self.prod3, self.T = [], [], []
        for i in range(rank):
            self.prod1.append(coords_cols(V.op_matrix(us[i], 1, k2) * U))
            P3 = V.op_matrix(us[i], 3, k2) * U
            self.prod3.append([w2._tf(P3[0, j]) for j in range(rank)])
            self.T.append(coords_x(V.op_matrix(us[i], 1, k1) * X1))
        self.act0 = [coords_cols(V.op_matrix(xs[a], 0, k2) * U) for a in range(21)]
        om = V.sugawara(xs, 1, 4)
        self.omega = coords_cols(flint.fmpq_mat(len(k2), 1, [w2._fq(om.get(k, 0)) for k in k2]))[0]
        self.L1 = coords_x(V.op_matrix(om, 2, k2) * U)
        self.wt = []
        for v in us:
            ws = {tuple(w2.pairing(V, h, k[0]) for h in self.H) for k in v}
            if len(ws) != 1:
                raise ArithmeticError("a basis vector is not a weight vector")
            self.wt.append(tuple(int(t) for t in ws.pop()))
        self.checks = {"dim_sp6": self.n, "dim_L2": rank, "c": str(2 * V.vac(V.prod(om, 3, om))),
                       "omega_virasoro": self.mul(self.omega, self.omega) == {i: 2 * c for i, c in self.omega.items()}}

    def mul(self, u, v):
        out = {}
        for a, ca in u.items():
            row = self.prod1[a]
            for b, cb in v.items():
                for k, c in row[b].items():
                    out[k] = out.get(k, 0) + ca * cb * c
        return {k: c for k, c in out.items() if c}

    def form(self, u, v):
        return sum(ca * cb * self.prod3[a][b] for a, ca in u.items() for b, cb in v.items())

    def T_of(self, u):
        import sympy as sp
        M = sp.zeros(self.n, self.n)
        for i, ci in u.items():
            for a in range(self.n):
                for k, c in self.T[i][a].items():
                    M[k, a] += _q(ci * c)
        return M

    def act(self, c):
        import sympy as sp
        M = sp.zeros(self.N, self.N)
        for a, ca in enumerate(c):
            if ca:
                for i in range(self.N):
                    for k, v in self.act0[a][i].items():
                        M[k, i] += _q(F(ca) * v)
        return M

    def ad(self, c):
        import sympy as sp
        M = sp.zeros(self.n, self.n)
        for a, ca in enumerate(c):
            if ca:
                for b in range(self.n):
                    for k, v in self.bracket[a][b].items():
                        M[k, b] += _q(F(ca) * v)
        return M

    def L1_rows(self):
        """the rows of omega_(2) (u -> sp6) as sparse dicts over the u-indices."""
        rows = [{} for _ in range(self.n)]
        for i in range(self.N):
            for k, v in self.L1[i].items():
                rows[k][i] = v
        return [r for r in rows if r]

    def mul1_rows(self, u):
        rows = {}
        for i in range(self.N):
            for k, c in self.mul(u, {i: F(1)}).items():
                rows.setdefault(k, {})[i] = c
        return list(rows.values())

    @staticmethod
    def add(*terms):
        return w2.add(*terms)

    def norm(self, c):
        return sum(F(c[a]) * F(c[b]) * self.form1[a][b] for a in range(3) for b in range(3))

    def weight(self, v):
        ws = {self.wt[i] for i in v}
        if len(ws) != 1:
            raise ArithmeticError("not a weight vector")
        return ws.pop()


def _sp_spectrum(M):
    """{eigenvalue: multiplicity} of a rational matrix whose characteristic polynomial splits over Q, else None."""
    import sympy as sp
    out = {}
    for fac, m in sp.factor_list(M.charpoly().as_expr())[1]:
        pl = sp.Poly(fac)
        if pl.degree() != 1:
            return None
        out[_f(-pl.all_coeffs()[1] / pl.all_coeffs()[0])] = int(m)
    return out


def _kernel_vectors(G, rows):
    """a basis of the common kernel (sparse dicts over the u-indices), exact."""
    return [{i: v for i, v in enumerate(b) if v} for b in w2.kernel(rows, G.N)]


def _weights(G, vectors):
    """{weight: [vectors]} for weight-homogeneous vectors (sparse dicts over the u-indices)."""
    out = {}
    for v in vectors:
        out.setdefault(G.weight(v), []).append(v)
    return out


def _homogeneous_kernel(G, rows):
    """the kernel of rows that preserve the weight grading, with a weight-homogeneous basis (computed weight by weight)."""
    out = []
    byw = {}
    for i in range(G.N):
        byw.setdefault(G.wt[i], []).append(i)
    for w, idx in sorted(byw.items()):
        pos = {i: t for t, i in enumerate(idx)}
        sub = []
        for r_ in rows:
            rr = {pos[i]: v for i, v in r_.items() if i in pos}
            if rr:
                sub.append(rr)
        for b in w2.kernel(sub, len(idx)):
            out.append({idx[t]: v for t, v in enumerate(b) if v})
    return out


def sp6_directions(G):
    """The classes, under the Weyl group, of the lines in the Cartan orthogonal to two independent weights of the
    quasi-primary space: [(c, (x, x), scale-invariant spectrum of ad x)], c primitive in the basis x_0, x_1, x_2."""
    import itertools
    import math
    qp = _homogeneous_kernel(G, G.L1_rows())
    wts = [w for w in _weights(G, qp) if any(w)]
    seen, out = set(), []
    for u, v in itertools.combinations(wts, 2):
        c = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        if not any(c):
            continue
        g = math.gcd(*c)
        c = tuple(t // g for t in c)
        ev = G.ad(list(c) + [0] * 18).eigenvals()
        nrm = G.norm(c)
        key = tuple(sorted(abs(_f(k)) for k, m in ev.items() for _ in range(m)))
        key = tuple(k * k / nrm for k in key)
        if key not in seen:
            seen.add(key)
            out.append((c, nrm, key))
    return out, len(qp)


def sp6_cubic():
    """the equation for delta from e_(1) e = 2e (alpha = 1/19, c_K = 68/37) and its rational roots."""
    import sympy as sp
    d = sp.symbols("d")
    cK = sp.Rational(68, 37)
    alpha = sp.Rational(1, 19)
    g2 = (alpha - alpha ** 2) / (2 * d)
    beta = (1 - alpha * d) / (2 - d)
    eq = sp.together(beta ** 2 + 2 * g2 * (2 - d) / cK - beta)
    num = sp.Poly(sp.numer(eq), d)
    roots = [r_ for r_ in sp.roots(num, filter="Q")]
    return {"polynomial": str(sp.factor(num.as_expr())), "rational_roots": [str(r_) for r_ in roots]}


def sp6_admissible(G, dirs, delta=F(36, 35)):
    """the directions with a weight nu of the weight-two space, nu(x)^2 / (2 (x, x)) = delta."""
    full = set(G.wt)
    out = []
    for c, nrm, _ in dirs:
        charges = {sum(ci * wi for ci, wi in zip(c, w)) for w in full}
        if any(F(q * q) / (2 * nrm) == delta for q in charges):
            out.append(c)
    return out


def sp6_principal(G):
    """c with ad(c . x) of eigenvalues +-2 (x3), +-4 (x2), +-6 (x2), +-8, +-10, 0 (x3): the principal element."""
    import itertools
    want = {-10: 1, -8: 1, -6: 2, -4: 2, -2: 3, 0: 3, 2: 3, 4: 2, 6: 2, 8: 1, 10: 1}
    for c in itertools.product(range(13), repeat=3):
        if any(c) and {int(k): m for k, m in G.ad(list(c) + [0] * 18).eigenvals().items()} == want:
            return c
    raise ArithmeticError("no principal element found")


def sp6_solve_b(G, h):
    """the h-invariant quasi-primary Virasoro vectors b of central charge 252/185 with b_(1) h = 0 whose support spans
    h-perp, up to the torus (four gauges, Groebner bases over Q): [{"b", "kernel", "spectrum", "gauge"}], the record."""
    import sympy as sp
    hrows = []                                              # h_(0) u = <h, wt> u
    for i in range(G.N):
        q = sum(F(h[a]) * G.wt[i][a] for a in range(3))
        if q:
            hrows.append({i: q})
    inv = _homogeneous_kernel(G, hrows + G.L1_rows())
    W = _weights(G, inv)
    zero = W[(0, 0, 0)]
    charged = sorted(w for w in W if any(w))
    pairs = []
    for w in charged:
        mw = tuple(-t for t in w)
        if (mw, w) not in pairs:
            pairs.append((w, mw))
    if len(pairs) != 2 or any(len(W[w]) != 1 for w in charged):
        raise ArithmeticError("unexpected invariant space")
    vecs = zero + [W[w][0] for pr in pairs for w in pr]
    D = len(vecs)
    z = list(sp.symbols("z0:%d" % len(zero)))
    p1, m1, p2, m2 = sp.symbols("p1 m1 p2 m2")
    syms = z + [p1, m1, p2, m2]
    P = [[G.mul(vecs[i], vecs[j]) for j in range(D)] for i in range(D)]
    eqs = []
    for k in range(G.N):
        e = sum(_q(P[i][j][k]) * syms[i] * syms[j] for i in range(D) for j in range(D) if k in P[i][j]) \
            - 2 * sum(_q(vecs[i][k]) * syms[i] for i in range(D) if k in vecs[i])
        e = sp.expand(e)
        if e != 0:
            eqs.append(e)
    eqs.append(sp.expand(sum(_q(G.form(vecs[i], vecs[j])) * syms[i] * syms[j] for i in range(D) for j in range(D))
                         - _q(C_B) / 2))
    lin = []
    for k in range(G.n):
        e = sp.expand(sum(_q(sum(ci * F(h[a]) * G.T[i][a].get(k, 0) for i, ci in vecs[s_].items() for a in range(3)))
                          * syms[s_] for s_ in range(D)))
        if e != 0:
            lin.append(e)
    rec = {"invariant_dim": D, "zero_weight": len(zero), "charged_pairs": [list(map(list, pr)) for pr in pairs],
           "gauges": {}}
    sols = []
    for name, gauge in [("p1=1,p2=1", {p1: 1, p2: 1}), ("p1=0,m1=1,p2=1", {p1: 0, m1: 1, p2: 1}),
                        ("p1=1,p2=0,m2=1", {p1: 1, p2: 0, m2: 1}), ("p1=0,m1=1,p2=0,m2=1", {p1: 0, m1: 1, p2: 0, m2: 1})]:
        es = [e for e in (sp.expand(e.subs(gauge)) for e in eqs) if e != 0]
        rest = [s_ for s_ in (m1, m2) if s_ not in gauge]
        L = lin + [e for e in es if sp.Poly(e, *z, *rest).total_degree() <= 1]
        sol = sp.solve(L, z, dict=True)
        if not sol:
            rec["gauges"][name] = {"groebner": ["1"], "solutions": 0}
            continue
        sol = sol[0]
        free = [s_ for s_ in z if s_ not in sol]
        es2 = [e for e in (sp.expand(e.subs(sol)) for e in es) if e != 0]
        vs = rest + free
        gb = sp.groebner(es2, *vs, order="lex", domain="QQ")
        found = sp.solve(gb.exprs, vs, dict=True) if gb.exprs != [1] else []
        rec["gauges"][name] = {"variables": [str(v) for v in vs], "groebner": [str(g) for g in gb.exprs],
                               "solutions": len(found)}
        for s_ in found:
            if any(not sp.Rational(v).is_rational for v in s_.values()):
                raise ArithmeticError("irrational solution")
            val = dict(gauge)
            val.update(s_)
            val.update({k: v.subs(s_) for k, v in sol.items()})
            b = w2.add(*[(_f(val[sy]), vecs[i]) for i, sy in enumerate(syms) if val.get(sy, 0) != 0])
            Tb = G.T_of(b)
            sols.append({"b": b, "kernel": int(G.n - Tb.rank()), "spectrum": _sp_spectrum(Tb), "gauge": name})
    return sols, rec


def sp6_solve_e(G, h, b):
    """e in P = Com(b): P_2 (dimension 5) with its charges, omega_x, omega_K and e = (1/19) omega_x + (37/38) omega_K +
    w_+ + g w_- with g (w_+, w_-) = 35/1444; the checks of e."""
    import sympy as sp
    import flint
    P2 = [{i: v for i, v in enumerate(x) if v} for x in w2.kernel(G.mul1_rows(b), G.N)]
    charge = [sum(F(h[a]) * G.wt[i][a] for a in range(3)) for i in range(G.N)]      # h_(0) u_i = charge_i u_i
    PB = w2.Basis([{("u", i): v for i, v in x.items()} for x in P2])
    Hm = sp.Matrix([[_q(c) for c in PB.coords({("u", i): charge[i] * v for i, v in x.items()})] for x in P2]).T
    ch = {}
    for val, _, vecs in Hm.eigenvects():
        ch[int(val)] = [w2.add(*[(_f(c), x) for c, x in zip(vec, P2)]) for vec in vecs]
    q0 = max(ch)
    if sorted(ch) != [-q0, 0, q0] or len(ch[q0]) != 1 or len(ch[-q0]) != 1:
        raise ArithmeticError("unexpected charges in P_2")
    wp, wm = ch[q0][0], ch[-q0][0]
    nrm = G.norm(h)
    delta = F(q0 * q0) / (2 * nrm)
    # omega_x: the neutral quasi-primary vector u with u_(1) h = h and u_(1) w_+ = delta w_+
    neutral = ch[0]
    t = sp.symbols("t0:%d" % len(neutral))
    L1 = sp.zeros(G.n, G.N)
    for i in range(G.N):
        for k, v in G.L1[i].items():
            L1[k, i] = _q(v)
    col = lambda v: sp.Matrix([_q(v.get(k, F(0))) for k in range(G.N)])                           # noqa: E731
    U = sp.Matrix.hstack(*[col(v) for v in neutral])
    eqs = list(L1 * U * sp.Matrix(t))
    hx = sp.Matrix([_q(F(h[a])) if a < 3 else 0 for a in range(G.n)])
    Th = sum((t[i] * G.T_of(neutral[i]) for i in range(len(neutral))), sp.zeros(G.n, G.n))
    eqs += list(Th * hx - hx)
    Wp = sum((t[i] * col(G.mul(neutral[i], wp)) for i in range(len(neutral))), sp.zeros(G.N, 1))
    eqs += list(Wp - _q(delta) * col(wp))
    s_ = sp.solve(eqs, t, dict=True)
    if len(s_) != 1 or any(v.free_symbols for v in s_[0].values()):
        raise ArithmeticError("omega_x not determined")
    om_x = w2.add(*[(_f(s_[0][ti]), neutral[i]) for i, ti in enumerate(t)])
    om_K = w2.add((1, G.omega), (-1, b), (-1, om_x))
    g2 = F(35, 1444) / G.form(wp, wm)
    e = w2.add((F(1, 19), om_x), (F(37, 38), om_K), (1, wp), (g2, wm))
    a = w2.add((1, G.omega), (-1, e), (-1, b))
    Te = G.T_of(e)
    com_e = len(w2.kernel(G.mul1_rows(e), G.N))
    checks = {"dim_P2": len(P2), "charges_P2": sorted(ch), "delta": str(delta),
              "omega_x_c": str(2 * G.form(om_x, om_x)), "omega_K_c": str(2 * G.form(om_K, om_K)),
              "e_virasoro": w2.add((1, G.mul(e, e)), (-2, e)) == {}, "c_e": str(2 * G.form(e, e)),
              "spectrum_e": {str(k): v for k, v in sorted((_sp_spectrum(Te) or {}).items())},
              "e_h": (Te * hx - hx / 19) == sp.zeros(G.n, 1), "dim_Com_e_2": com_e,
              "a_virasoro": w2.add((1, G.mul(a, a)), (-2, a)) == {}, "c_a": str(2 * G.form(a, a)),
              "e_b_commute": G.mul(e, b) == {} and G.mul(b, e) == {}}
    return e, checks


def sp6_pair(index=328):
    rec = record(index)
    G = Griess()
    cub = sp6_cubic()
    dirs, n_qp = sp6_directions(G)
    adm = sp6_admissible(G, dirs)
    h = sp6_principal(G)
    sols, rec_b = sp6_solve_b(G, h)
    spec_b = {F(k): v for k, v in rec["spectrum_b"].items()}
    one = [s_ for s_ in sols if s_["spectrum"] == spec_b]
    e, chk = sp6_solve_e(G, h, one[0]["b"]) if len(one) == 1 else (None, {})
    exp = rec.get("expected") or {}
    norms = sorted(int(n) for _, n, _ in dirs)
    out = {"griess": G.checks, "quasi_primary": n_qp, "cubic": cub,
           "directions": [{"c": list(c), "norm": str(n)} for c, n, _ in dirs], "admissible": [list(c) for c in adm],
           "principal": list(h), "norm_principal": str(G.norm(h)), "b": rec_b,
           "b_solutions": [{"kernel": int(s_["kernel"]), "gauge": s_["gauge"],
                            "spectrum": {str(k): v for k, v in sorted((s_["spectrum"] or {}).items())},
                            "vector": {str(k): str(v) for k, v in sorted(s_["b"].items())}} for s_ in sols],
           "e": {str(k): str(v) for k, v in sorted(e.items())} if e else None, "checks": chk}
    out["partner"] = commutant_partner(327, 329, index)
    out["ok"] = bool(
        out["partner"]["ok"] and G.checks == {"dim_sp6": 21, "dim_L2": 126, "c": "21/5", "omega_virasoro": True} and n_qp == 105
        and cub["rational_roots"] == ["36/35"] and len(dirs) == 6 and norms == exp.get("direction_norms")
        and len(adm) == 1 and G.norm(adm[0]) == 70 and G.norm(h) == 70 and len(sols) == 2 and len(one) == 1
                     and sorted(s_["kernel"] for s_ in sols) == [1, 3]
                     and {k: v["solutions"] for k, v in rec_b["gauges"].items()} == exp.get("gauge_solutions")
                     and {k: v["groebner"] for k, v in rec_b["gauges"].items()} == exp.get("gauge_groebner")
                     and chk.get("e_virasoro") and chk.get("c_e") == "35/19" and chk.get("e_h")
                     and chk.get("spectrum_e") == exp.get("spectrum_e") and chk.get("dim_P2") == 5
                     and chk.get("dim_Com_e_2") == 2 and chk.get("a_virasoro") and chk.get("c_a") == "700/703"
                     and chk.get("delta") == "36/35" and chk.get("e_b_commute") and out["e"] == exp.get("e"))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# No. 78: C = Com_V(D4,1) inside V_{sqrt2 A2}; the reductions 375, 376, 549
# ---------------------------------------------------------------------------------------------------------------------

D4_GRAM_W = [[4, -2], [-2, 4]]                 # L = sqrt2 A2 in the basis (alpha_1, alpha_2), common coordinates
D4_GRAM_SECTOR = [[1, -1], [-1, 4]]            # M_a = Z lambda_a + Z alpha_(a+1), lambda_a = alpha_a / 2
D4_ALPHA = {1: (1, 0), 2: (0, 1), 3: (-1, -1)}
D4_PRIME = 1000000009                          # = 1 mod 4 and a square root of -7 exists: the residues of Q(i, sqrt 7)


def cocycle(G, x, y):
    """The bilinear cocycle of the kernel: eps(alpha_i, alpha_j) = -1 (i = j), (-1)^G_ij (i < j), 1 (i > j)."""
    e = 0
    for i in range(len(G)):
        if x[i]:
            for j in range(len(G)):
                if y[j] and (i == j or (i < j and G[i][j] % 2)):
                    e += x[i] * y[j]
    return -1 if e % 2 else 1


class D4Model:
    """W = V_L (L = sqrt2 A2) and the three fermion sectors V_{M_a} (lattice vertex superalgebras), all with the cocycle
    of the kernel, and the embeddings phi_a: W -> V_{M_a}.  phi_a maps e^beta to c_a(beta) e^beta (beta in the basis of
    M_a) and the oscillators linearly; c_a(beta + gamma) = c_a(beta) c_a(gamma) eta_a(beta, gamma) with eta_a the
    quotient of the two cocycles on L (symmetric and bilinear), so phi_a is an isomorphism onto the even part generated
    by L (checked on products)."""

    def __init__(self, lmax_w=5):
        import sympy as sp
        self.W = w2.Lattice(D4_GRAM_W, lmax=lmax_w)
        self.M = w2.Lattice(D4_GRAM_SECTOR, lmax=3)
        self.B = {}
        for a in (1, 2, 3):
            la = [sp.Rational(x, 2) for x in D4_ALPHA[a]]
            be = D4_ALPHA[a % 3 + 1]
            self.B[a] = sp.Matrix([[la[0], be[0]], [la[1], be[1]]])     # columns: the sector basis in common coordinates
        self.eta = {}
        for a in (1, 2, 3):
            Bi = self.B[a].inv()
            sec = lambda n: [int(x) for x in Bi * sp.Matrix(n)]                                   # noqa: E731
            e = lambda x, y: cocycle(D4_GRAM_W, x, y) * cocycle(D4_GRAM_SECTOR, sec(x), sec(y))   # noqa: E731
            self.eta[a] = (e((1, 0), (1, 0)), e((0, 1), (0, 1)), e((1, 0), (0, 1)), e((0, 1), (1, 0)))
            if self.eta[a][2] != self.eta[a][3]:
                raise ArithmeticError("the quotient of the cocycles is not symmetric")

    def c(self, a, n):
        e11, e22, e12, _ = self.eta[a]
        n1, n2 = n
        return e11 ** ((n1 * (n1 - 1) // 2) % 2) * e22 ** ((n2 * (n2 - 1) // 2) % 2) * e12 ** ((n1 * n2) % 2)

    def _convert(self, vec, M, integral):
        import sympy as sp
        out = {}
        for (beta, osc), cval in vec.items():
            b = M * sp.Matrix(beta)
            if not all(x.is_integer for x in b):
                raise ValueError(f"{beta} does not map to an integral vector")
            bkey = (int(b[0]), int(b[1]))
            terms = [((), sp.Integer(1))]
            for (nm, i) in osc:
                terms = [(o + ((nm, k),), cc * M[k, i]) for o, cc in terms for k in range(2) if M[k, i] != 0]
            for o, cc in terms:
                key = (bkey, tuple(sorted(o, reverse=True)))
                out[key] = sp.expand(out.get(key, 0) + cval * cc)
        return {k: v for k, v in out.items() if v != 0}

    def to_sector(self, vec, a):
        """phi_a: a vector of W (common coordinates) into the sector a."""
        v = self._convert(vec, self.B[a].inv(), True)
        return {k: val * self.c(a, self._common(k[0], a)) for k, val in v.items()}

    def _common(self, s_, a):
        import sympy as sp
        n = self.B[a] * sp.Matrix(s_)
        return (int(n[0]), int(n[1]))

    def from_sector(self, vec, a):
        """phi_a^-1 on the even part generated by L."""
        v = {k: val * self.c(a, self._common(k[0], a)) for k, val in vec.items()}
        return self._convert(v, self.B[a], True)

    @staticmethod
    def prod(L, x, m, y):
        """x_(m) y for vectors with sympy coefficients (products of basis states from the kernel)."""
        import sympy as sp
        out = {}
        for ka, ca in x.items():
            for kb, cb in y.items():
                for k, v in L.prod({ka: F(1)}, m, {kb: F(1)}).items():
                    out[k] = out.get(k, 0) + ca * cb * sp.Rational(v.numerator, v.denominator)
        out = {k: sp.expand(v) for k, v in out.items()}
        return {k: v for k, v in out.items() if v != 0}


def _d4_primaries():
    """e^lambda nu(-1), e^-lambda nu(-1), e^nu, e^-nu (nu = lambda + alpha' = (1, 1), norm 3, orthogonal to lambda):
    the weight-3/2 Virasoro primaries of V_{lambda + L} in the sector basis."""
    import sympy as sp
    nu = (1, 1)

    def cur(beta):
        return {(tuple(beta), ((1, i),)): sp.Integer(nu[i]) for i in range(2) if nu[i]}
    return [cur((1, 0)), cur((-1, 0)), {(nu, ()): sp.Integer(1)}, {((-1, -1), ()): sp.Integer(1)}]


def _combination(coefficients, vectors):
    import sympy as sp
    out = {}
    for c, v in zip(coefficients, vectors):
        for k, val in v.items():
            out[k] = sp.expand(out.get(k, 0) + c * val)
    return {k: v for k, v in out.items() if v != 0}


def d4_conditions(model):
    """The 2 x 2 minors of (u_b(1) G_a, G_a), u_b = G_b(0) G_b moved to sector a, for G_a = xp e^l nu + xm e^-l nu +
    yp e^nu + ym e^-nu: {(a, b): [polynomials]}, the variables, the norms G_a(2) G_a (sympy)."""
    import itertools
    import sympy as sp
    var = {a: sp.symbols(f"xp{a} xm{a} yp{a} ym{a}") for a in (1, 2, 3)}
    bas = _d4_primaries()
    G = {a: _combination(var[a], bas) for a in (1, 2, 3)}
    M = model.M
    u = {a: model.from_sector(model.prod(M, G[a], 0, G[a]), a) for a in (1, 2, 3)}
    norms = {a: model.prod(M, G[a], 2, G[a]).get(((0, 0), ()), 0) for a in (1, 2, 3)}
    eqs = {}
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            w = model.prod(M, model.to_sector(u[b], a), 1, G[a])
            keys = sorted(set(w) | set(G[a]), key=str)
            eqs[(a, b)] = [m for k1, k2 in itertools.combinations(keys, 2)
                           for m in [sp.expand(w.get(k1, 0) * G[a].get(k2, 0) - w.get(k2, 0) * G[a].get(k1, 0))] if m != 0]
    return var, norms, eqs


def d4_diagonal_form(var, eqs):
    """The common quadratic factor Q = q1 xp xm + q2 yp ym of the diagonal minors (a, a), and the check that every
    diagonal minor is a monomial times Q."""
    import sympy as sp
    xp, xm, yp, ym = var[1]
    g = 0
    for m in eqs[(1, 1)]:
        g = sp.gcd(g, m)
    cands = [f for f, _ in sp.factor_list(g)[1] if sp.Poly(f, xp, xm, yp, ym).total_degree() == 2]
    if len(cands) != 1:
        raise ArithmeticError(f"no quadratic factor in {g}")
    Q = sp.Poly(cands[0], xp, xm, yp, ym)
    q1, q2 = Q.coeff_monomial(xp * xm), Q.coeff_monomial(yp * ym)
    if Q.as_expr() != q1 * xp * xm + q2 * yp * ym:
        raise ArithmeticError(f"unexpected factor {Q}")
    ok = all(sp.Poly(sp.cancel(m / Q.as_expr()), xp, xm, yp, ym).is_monomial for m in eqs[(1, 1)])
    return q1, q2, ok


def _d4_type_sub(var, a, typ, q):
    import sympy as sp
    xp, xm, yp, ym = var[a]
    X, y, z, w = sp.symbols(f"X{a} y{a} z{a} w{a}")
    if typ == "A":                                      # xp = xm = 0, yp ym != 0
        return {xp: 0, xm: 0, yp: 1, ym: y}, [z * y - 1]
    if typ == "B":                                      # yp = ym = 0, xp xm != 0
        return {yp: 0, ym: 0, xp: 1, xm: X}, [z * X - 1]
    return {xp: 1, xm: X, yp: y, ym: -q * X * z}, [z * y - 1, w * X - 1]       # q1 xp xm + q2 yp ym = 0, all non-zero


def d4_types(var, eqs, q):
    """{types: the cross conditions have a solution with all coefficients of each type non-zero} over the 27 types."""
    import itertools
    import sympy as sp
    out = {}
    for types in itertools.product("ABC", repeat=3):
        sub, extra = {}, []
        for a, t in zip((1, 2, 3), types):
            s_, e = _d4_type_sub(var, a, t, q)
            sub.update(s_)
            extra += e
        polys = [p_ for ms in eqs.values() for m in ms for p_ in [sp.expand(m.subs(sub))] if p_ != 0] + extra
        syms = sorted(set().union(*[p_.free_symbols for p_ in polys]), key=str)
        out["".join(types)] = sp.groebner(polys, *syms, order="grevlex").exprs != [1]
    return out


def d4_mixed(var, eqs, q):
    """Type CCC with the torus and the scalings fixed: G_1 = (1, 1, r, r) with r^2 = -q (q = q1 / q2), xp_2 = xp_3 = 1.
    Returns (the reduced Groebner basis, the solutions {a: (xp, xm, yp, ym)})."""
    import sympy as sp
    r = sp.sqrt(-q)
    ext = [] if r.is_rational else [r]
    sub = dict(zip(var[1], (1, 1, r, r)))
    extra = []
    for a in (2, 3):
        xp, xm, yp, ym = var[a]
        X, y, z = sp.symbols(f"X{a} y{a} z{a}")
        sub.update({xp: 1, xm: X, yp: y, ym: -q * X * z})
        extra.append(z * y - 1)
    polys = [p_ for ms in eqs.values() for m in ms for p_ in [sp.expand(m.subs(sub))] if p_ != 0] + extra
    syms = sp.symbols("z2 z3 X2 X3 y2 y3")
    gb = sp.groebner(polys, *syms, order="lex", extension=ext) if ext else sp.groebner(polys, *syms, order="lex")
    sols = []
    for so in sp.solve(gb.exprs, syms, dict=True):
        val = {str(k): sp.nsimplify(sp.simplify(v)) for k, v in so.items()}
        sols.append({1: (sp.Integer(1), sp.Integer(1), r, r),
                     2: (sp.Integer(1), val["X2"], val["y2"], sp.simplify(-q * val["X2"] / val["y2"])),
                     3: (sp.Integer(1), val["X3"], val["y3"], sp.simplify(-q * val["X3"] / val["y3"]))})
    return gb, sols


def d4_tci(model, solution):
    """t_a = (c / 3N) G_a(0) G_a in W with c from t(3)t = c/2; the checks t_a(1) t_a = 2 t_a, t_b(1) G_a = kappa G_a and
    the linear relation of (omega, t_1, t_2, t_3)."""
    import sympy as sp
    bas = _d4_primaries()
    M = model.M
    G = {a: _combination(solution[a], bas) for a in (1, 2, 3)}
    t, cc, vir = {}, {}, True
    for a in (1, 2, 3):
        N = sp.simplify(model.prod(M, G[a], 2, G[a]).get(((0, 0), ()), 0))
        ua = model.prod(M, G[a], 0, G[a])
        c = sp.simplify(9 * N ** 2 / (2 * sp.simplify(model.prod(M, ua, 3, ua).get(((0, 0), ()), 0))))
        ta = {k: sp.simplify(v * c / (3 * N)) for k, v in ua.items()}
        tt = model.prod(M, ta, 1, ta)
        vir = vir and all(sp.simplify(tt.get(k, 0) - 2 * ta.get(k, 0)) == 0 for k in set(tt) | set(ta))
        cc[a] = c
        t[a] = {k: sp.simplify(v) for k, v in model.from_sector(ta, a).items()}
    kappa = {}
    for a in (1, 2, 3):
        k0 = next(iter(G[a]))
        for b in (1, 2, 3):
            w = model.prod(M, model.to_sector(t[b], a), 1, G[a])
            lam = sp.simplify(w.get(k0, 0) / G[a][k0])
            if any(sp.simplify(w.get(k, 0) - lam * G[a].get(k, 0)) != 0 for k in set(w) | set(G[a])):
                raise ArithmeticError("G_a is not an eigenvector")
            kappa[(b, a)] = lam
    om = {k: sp.Rational(v.numerator, v.denominator) for k, v in model.W.omega().items()}
    keys = sorted(set().union(*[set(t[a]) for a in t]) | set(om), key=str)
    Mx = sp.Matrix([[sp.simplify(v.get(k, 0)) for k in keys] for v in (om, t[1], t[2], t[3])])
    ns = Mx.T.nullspace()
    rel = [sp.simplify(x / ns[0][1]) for x in ns[0]] if len(ns) == 1 else None
    return {"c": cc, "virasoro": vir, "kappa": kappa, "t": t, "relation": rel}


def _red_mod(expr, p, roots):
    """an element of Q(i, sqrt 7) (sympy) modulo p, with i -> roots[0], sqrt 7 -> roots[1]."""
    import sympy as sp
    s7, j = sp.symbols("s7 jj")
    e = sp.nsimplify(expr).subs({sp.sqrt(7): s7, sp.I: j, sp.sqrt(-7): j * s7})
    num, den = sp.fraction(sp.together(e))

    def ev(z):
        z = sp.expand(z)
        if not z.free_symbols:
            return int(z) % p
        return int(sp.Poly(z, s7, j).eval({s7: roots[1], j: roots[0]})) % p
    return ev(num) * pow(ev(den), -1, p) % p


def generated_dims(W, generators, nmax, p):
    """Ranks modulo p of the weight spaces 0..nmax of the subalgebra of W generated by weight-two vectors (residues
    {key: int}): the span of the vacuum closed under all modes of the generators within the weights <= nmax (lower bounds
    of the dimensions over the number field)."""
    import numpy as np
    keys = {n: W.keys(n) for n in range(nmax + 1)}
    idx = {n: {k: i for i, k in enumerate(keys[n])} for n in keys}
    Kp = w2.lvoa.Kernel(W.G, maxosc=8, modulus=p)
    tg = {n: Kp.target(keys[n]) for n in keys}
    rows = {n: {} for n in keys}                             # pivot -> row (numpy int64 vector modulo p)

    def add(n, v):
        v = v % p
        for piv in sorted(rows[n]):
            if v[piv]:
                v = (v - v[piv] * rows[n][piv]) % p
        nz = np.nonzero(v)[0]
        if not len(nz):
            return None
        i = int(nz[0])
        v = v * pow(int(v[i]), -1, p) % p
        for piv in list(rows[n]):
            if rows[n][piv][i]:
                rows[n][piv] = (rows[n][piv] - rows[n][piv][i] * v) % p
        rows[n][i] = v
        return v
    cache = {}

    def action(g, k, n):
        """the matrix (modulo p) of generators[g]_(k): weight n -> n + 1 - k."""
        key = (g, k, n)
        if key not in cache:
            m = n + 1 - k
            A = np.zeros((len(keys[m]), len(keys[n])), dtype=object)
            enc = Kp.encode(keys[n])
            for ka, ca in generators[g].items():
                r_, c_, num, _ = tg[m].block(ka, k, enc)
                for i, j, u in zip(r_.tolist(), c_.tolist(), num.tolist()):
                    A[i, j] = (A[i, j] + ca * u) % p
            cache[key] = A
        return cache[key]
    v0 = np.zeros(len(keys[0]), dtype=object)
    v0[0] = 1
    todo = [(0, add(0, v0))]
    while todo:
        n, v = todo.pop()
        for g in range(len(generators)):
            for m in range(nmax + 1):
                k = n + 1 - m
                if k < -nmax - 2:
                    continue
                out = action(g, k, n).dot(v) % p
                if any(out):
                    w = add(m, out)
                    if w is not None:
                        todo.append((m, w))
    return [len(rows[n]) for n in range(nmax + 1)]


def _minus_one_conjugate(t1, t2):
    """Is {t_a} of the second solution the image of {t_a} of the first under the lift of -1 (e^beta -> chi(beta)
    e^-beta, h -> -h) for a character chi of L?  Exact: the oscillator parts agree, the ratios chi(beta) are well defined
    and multiplicative."""
    import sympy as sp
    ratios = {}
    for a in (1, 2, 3):
        for (beta, osc), val in t1[a].items():
            img = ((-beta[0], -beta[1]), osc)                 # the quadratic oscillator part is even in h
            other = t2[a].get(img, 0)
            if not any(beta):
                if sp.simplify(other - val) != 0:
                    return False
            else:
                ratios.setdefault(img[0], set()).add(sp.nsimplify(sp.simplify(other / val)))
    if any(len(v) != 1 for v in ratios.values()):
        return False
    chi = {b: v.pop() for b, v in ratios.items()}
    c1, c2 = chi.get((1, 0)), chi.get((0, 1))
    if c1 is None or c2 is None:
        # the basis characters from two independent momenta
        bs = list(chi)
        return all(sp.simplify(chi[b] * chi.get(tuple(-x for x in b), 1 / chi[b]) - 1) == 0 for b in bs)
    return all(sp.simplify(v - c1 ** b[0] * c2 ** b[1]) == 0 for b, v in chi.items())


@lru_cache(maxsize=None)
def d4_commutant_78():
    """The computations of No. 78 (cached: Nos. 375, 376, 549 use them)."""
    import sympy as sp
    from ..residue import certified
    t0 = time.time()
    parts = certified.principal_parts(78, ("D4,1",), free_integral=True)
    out = {"residue": {"principal_parts": len(parts), "survivors": sum(p["survives"] for p in parts),
                       "p": [[q["p"] for q in pp["principal_part"]] for pp in parts],
                       "vacuum_C": parts[0]["vacuum"] if len(parts) == 1 else None}}
    model = D4Model()
    # phi_a is an isomorphism onto its image: products of W-states agree (a few weight-1 and weight-2 states)
    Wst = [{((1, 0), ()): F(1)}, {((0, 1), ()): F(1)}, {((-1, -1), ()): F(1)}, {((0, 0), ((1, 0),)): F(1)}]
    hom = True
    for a in (1, 2, 3):
        for x in Wst:
            for y in Wst:
                for m in (0, 1):
                    xs = {k: sp.Rational(v.numerator, v.denominator) for k, v in x.items()}
                    ys = {k: sp.Rational(v.numerator, v.denominator) for k, v in y.items()}
                    lhs = model.to_sector(D4Model.prod(model.W, xs, m, ys), a)
                    rhs = D4Model.prod(model.M, model.to_sector(xs, a), m, model.to_sector(ys, a))
                    hom = hom and lhs == rhs
    out["phi_homomorphism"] = hom
    var, norms, eqs = d4_conditions(model)
    q1, q2, diag_ok = d4_diagonal_form(var, eqs)
    q = sp.Rational(q1, q2)
    out["diagonal_factor"] = f"{q1} xp xm + {q2} yp ym"
    out["diagonal_minors_divisible"] = diag_ok
    types = d4_types(var, eqs, q)
    out["types"] = sorted(k for k, v in types.items() if v)
    gb, sols = d4_mixed(var, eqs, q)
    out["groebner_CCC"] = [str(g) for g in gb.exprs]
    data = [d4_tci(model, s_) for s_ in sols]
    out["solutions"] = [{"G": {str(a): [str(x) for x in s_[a]] for a in s_}, "c": {str(k): str(v) for k, v in d["c"].items()},
                         "virasoro": d["virasoro"], "kappa": {f"t_{b}(1)G_{a}": str(v) for (b, a), v in d["kappa"].items()},
                         "relation (omega, t1, t2, t3)": [str(x) for x in d["relation"]] if d["relation"] else None}
                        for s_, d in zip(sols, data)]
    out["exchanged_by_minus_one"] = len(data) == 2 and _minus_one_conjugate(data[0]["t"], data[1]["t"])
    p = D4_PRIME
    from sympy.ntheory import sqrt_mod
    roots = (sqrt_mod(p - 1, p), sqrt_mod(7, p))
    gens = [{k: _red_mod(v, p, roots) for k, v in data[0]["t"][a].items()} for a in (1, 2, 3)] if data else []
    nmax = 5
    out["generated_by_t"] = generated_dims(model.W, gens, nmax, p) if gens else None
    heis = [{((0, 0), ((1, i), (1, j))): 1} for i in range(2) for j in range(i + 1)]
    out["generated_by_heisenberg_quadratics"] = generated_dims(model.W, heis, 4, p)
    out["dims_W"] = [len(model.W.keys(n)) for n in range(nmax + 1)]
    out["lowest_weight_bound"] = str(F(20, 21) * 3 * F(3, 2))
    vac = out["residue"]["vacuum_C"] or []
    out["seconds"] = round(time.time() - t0, 2)
    rec = record(78)
    out["ok"] = bool(
        out["groebner_CCC"] == rec["groebner_CCC"] and out["types"] == rec["types"]
        and out["diagonal_factor"] == rec["diagonal_factor"] and vac[:6] == rec["vacuum_C"]
        and out["generated_by_t"] == rec["generated_by_t"]
        and out["generated_by_heisenberg_quadratics"] == rec["generated_by_heisenberg_quadratics"] and
        out["residue"]["survivors"] == 1 and out["residue"]["p"] == [[1, 1, 1]] and vac[:6] == [1, 0, 3, 4, 10, 16]
        and hom and diag_ok and out["types"] == ["AAA", "CCC"] and len(sols) == 2
        and all(set(d["c"].values()) == {sp.Rational(7, 10)} and d["virasoro"] for d in data)
        and all(d["relation"] is not None and [sp.nsimplify(x) for x in d["relation"]] == [sp.Rational(-21, 20), 1, 1, 1]
                for d in data)
        and all(v == sp.Rational(3, 80) for d in data for (b, a), v in d["kappa"].items() if a != b)
        and out["exchanged_by_minus_one"] and out["generated_by_t"] == vac[:nmax + 1]
        and out["generated_by_heisenberg_quadratics"][4] > vac[4]
        and F(out["lowest_weight_bound"]) < 5)
    return out


def _char_set(cand, n=16):
    """the characters of a candidate as a sorted list of (lowest weight, n coefficients)."""
    return sorted((F(h), tuple(ch[:n])) for h, ch in zip(cand["h"], cand["characters"]))


def _combine(terms, n=16):
    """sum of q^h_t series_t (each a q-series of its own lowest weight h_t) as (lowest weight, n coefficients); the
    weights differ by integers."""
    h0 = min(h for h, _ in terms)
    out = [0] * n
    for h, ser in terms:
        sh = h - h0
        if sh.denominator != 1:
            raise ArithmeticError("the weights do not differ by integers")
        for i, x in enumerate(ser[:max(0, n - int(sh))]):
            out[i + int(sh)] += x
    return h0, tuple(out)


def _invertibles(d):
    """the invertible objects of a datum (exact, from the fusion rules: a x a* = 1)."""
    from .. import data
    N, conj = data.fusion_tensor(d), data.conjugation(d)
    return [a for a in range(d["rank"]) if sum(N[a][conj[a]]) == 1]


def _fuse_simple(N, a, x):
    """the simple object a x x (ArithmeticError when the product is not simple)."""
    zs = [z for z, m in enumerate(N[a][x]) if m]
    if len(zs) != 1 or N[a][x][zs[0]] != 1:
        raise ArithmeticError("the product is not simple")
    return zs[0]


def reduction_375():
    """V on No. 375: n_1 = 31, the module b of weight 1 has a top space of dimension 50; 31 + 50 = 81 = dim e6 + dim sl2,
    c = 7 = c(E6,1) + c(A1,1).  The characters of No. 375 are those of No. 78 times those of A1,1 (exact, 16 levels)."""
    from .. import data
    from ..standard import blocks
    c381, c78 = data.candidate(375), data.candidate(78)
    ib = [i for i, h in enumerate(c381["h"]) if F(h) == 1]
    A = blocks.block("A1,1")
    prod = sorted(_combine([(F(h) + A.h(a), blocks.mul(ch, A.series(a, 16), 16))]) for h, ch in
                  zip(c78["h"], c78["characters"]) for a in A.labels())
    n1, top_b = c381["characters"][0][1], (c381["characters"][ib[0]][0] if len(ib) == 1 else None)
    ok = len(ib) == 1 and n1 + top_b == 78 + 3 and F(c381["c"]) == 6 + 1 and prod == _char_set(c381)
    return {"n_1": n1, "top_of_b": top_b, "currents": n1 + top_b if top_b else None, "product_with_78": prod == _char_set(c381),
            "ok": ok}


def reduction_376():
    """The semion reduction of No. 376: J the invertible object of weight 3/4 (order two), W = V x A1,1 + V_J x L(1); the
    local modules X x a + JX x (a + 1) have exactly the characters of No. 78 (exact, 16 levels)."""
    from .. import data
    from ..standard import blocks
    c382, c78 = data.candidate(376), data.candidate(78)
    d = data.datum(c382["atlas_id"])
    N = data.fusion_tensor(d)
    A = blocks.block("A1,1")
    a0, a1 = A.vacuum(), next(x for x in A.labels() if x != A.vacuum())
    hs = [F(h) for h in c382["h"]]
    Js = [j for j in _invertibles(d) if j and hs[j] % 1 == F(3, 4) and _fuse_simple(N, j, j) == 0]
    if len(Js) != 1:
        return {"invertible_semions": Js, "ok": False}
    J = Js[0]
    mods = set()
    for x in range(d["rank"]):
        jx = _fuse_simple(N, J, x)
        for a, b in ((a0, a1), (a1, a0)):
            if (hs[jx] + A.h(b) - hs[x] - A.h(a)) % 1 == 0:
                mods.add(_combine([(hs[x] + A.h(a), blocks.mul(c382["characters"][x], A.series(a, 16), 16)),
                                   (hs[jx] + A.h(b), blocks.mul(c382["characters"][jx], A.series(b, 16), 16))]))
    got = sorted(mods)
    return {"J": J, "h_J": str(hs[J]), "modules": len(got), "characters_of_78": got == _char_set(c78),
            "ok": got == _char_set(c78)}


def reduction_549():
    """The Fibonacci reduction of No. 549: tau the object of weight 3/5 with tau x tau = 1 + tau; W = V x G2,1 + V_tau x
    G2,1(7): for each module X with tau x X simple and h_X = h_(tau X) + 2/5 mod 1, X x G(0) + (tau X) x G(7); these have
    exactly the characters of No. 78 (exact, 16 levels)."""
    from .. import data
    from ..standard import blocks
    c563, c78 = data.candidate(549), data.candidate(78)
    d = data.datum(c563["atlas_id"])
    N = data.fusion_tensor(d)
    G = blocks.block("G2,1")
    g0, g7 = G.vacuum(), next(x for x in G.labels() if x != G.vacuum())
    hs = [F(h) for h in c563["h"]]
    taus = [t for t in range(d["rank"]) if hs[t] % 1 == F(3, 5) and sorted(z for z, m in enumerate(N[t][t]) for _ in
                                                                           range(m)) == sorted([0, t])]
    if len(taus) != 1:
        return {"fibonacci_objects": taus, "ok": False}
    tau = taus[0]
    mods = []
    for x in range(d["rank"]):
        try:
            z = _fuse_simple(N, tau, x)
        except ArithmeticError:
            continue
        if (hs[x] - hs[z] - G.h(g7)) % 1 == 0:
            mods.append(_combine([(hs[x], blocks.mul(c563["characters"][x], G.series(g0, 16), 16)),
                                  (hs[z] + G.h(g7), blocks.mul(c563["characters"][z], G.series(g7, 16), 16))]))
    got = sorted(mods)
    return {"tau": tau, "modules": len(got), "characters_of_78": got == _char_set(c78), "ok": got == _char_set(c78)}


def d4_commutant(index):
    """No. 78 and the three candidates reduced to it."""
    base = d4_commutant_78()
    if index == 78:
        return base
    red = {375: reduction_375, 376: reduction_376, 549: reduction_549}[index]()
    return {"reduction": red, "no_78": {k: v for k, v in base.items() if k != "solutions"},
            "ok": bool(red["ok"] and base["ok"])}


# ---------------------------------------------------------------------------------------------------------------------
# No. 305: C = Com_V(D5,1)
# ---------------------------------------------------------------------------------------------------------------------

def _residue(index, names, all_occur=False):
    """The certified commutant residue test: the principal parts with their verdicts.  all_occur: in the case that every module
    of U occurs in V, where the vacuum module of the commutant occurs in no other V-module."""
    from ..residue import certified
    return [{"p": [q["p"] for q in pp["principal_part"]], "vacuum": pp.get("vacuum"), "survives": pp["survives"],
             "non_negative": pp.get("non_negative"), "rows_reproduced": pp.get("rows_reproduced")}
            for pp in certified.principal_parts(index, tuple(names), free_integral=not all_occur)]


def _unitary_virasoro(c):
    """is c a unitary Virasoro central charge (c >= 1 or 1 - 6/(m(m+1)), m >= 3)?"""
    if c >= 1:
        return True
    if c <= 0:
        return False
    t = 6 / (1 - c)                                          # m(m+1)
    if t.denominator != 1:
        return False
    m = int((t.numerator * 4 + 1) ** 0.5 // 2)
    return any(k * (k + 1) == t and k >= 2 for k in (m - 1, m, m + 1))


def _unitary_n1(c):
    """is c a unitary N = 1 central charge (c >= 3/2 or 3/2 - 12/(m(m+2)), m >= 3)?"""
    if c >= F(3, 2):
        return True
    if c <= 0:
        return False
    t = 12 / (F(3, 2) - c)                                   # m(m+2)
    if t.denominator != 1:
        return False
    return any(k * (k + 2) == t for k in range(2, int(t) + 1))


def d5_frame(index=305):
    from ..standard import blocks
    parts = _residue(305, ["D5,1"])
    vac = parts[0]["vacuum"] if len(parts) == 1 else []
    cp = F(91, 55)
    pairs = []
    m = 3
    while 1 - F(6, m * (m + 1)) <= cp / 2:
        c1 = 1 - F(6, m * (m + 1))
        if _unitary_virasoro(cp - c1):
            pairs.append((str(c1), str(cp - c1)))
        m += 1
    T, M = blocks.block("M(5,4)"), blocks.block("M(12,11)")
    kac = sorted({M.h(l) for l in M.labels()})
    halves = [str(x) for x in kac if x % 1 == F(1, 2)]
    needed = sorted({(-T.h(t)) % 1 for t in T.labels()})     # weights mod 1 that a partner of L(7/10, t) needs
    partners = {str(x): [str(h) for h in kac if h % 1 == x] for x in needed}
    n = len(vac)

    def char(terms):
        out = [0] * n
        for t, ms in terms:
            for mm in ms:
                h = T.h(t) + M.h(mm)
                ser = blocks.mul(T.series(t, n), M.series(mm, n), n)
                for i in range(n - int(h)):
                    out[i + int(h)] += ser[i]
        return out
    t0, t32 = (1, 1), (1, 4)
    options = {"T(0) x [M(0) + M(8)] + T(3/2) x [M(7/2) + M(45/2)]": char([(t0, [(1, 1), (1, 7)]), (t32, [(1, 5), (1, 11)])]),
               "T(0) x M(0) + T(3/2) x M(7/2)": char([(t0, [(1, 1)]), (t32, [(1, 5)])]),
               "T(0) x M(0) + T(3/2) x M(45/2)": char([(t0, [(1, 1)]), (t32, [(1, 11)])])}
    matching = [k for k, v in options.items() if v == vac]
    out = {"residue": parts, "vacuum_C": vac, "unitary_pairs": pairs,
           "N1_unitary": {"7/10": _unitary_n1(F(7, 10)), "21/22": _unitary_n1(F(21, 22)), "127/110": _unitary_n1(F(127, 110))},
           "three_halves_weight_of_M(12,11)": F(3, 2) in kac, "half_integral_weights_M(12,11)": halves,
           "partners_of_L(7/10,t)": partners, "options": {k: v for k, v in options.items()}, "matching": matching}
    out["ok"] = bool(
        len(parts) == 1 and parts[0]["survives"] and vac[:6] == [1, 0, 2, 2, 5, 7]
        and sorted(pairs) == [("1/2", "127/110"), ("7/10", "21/22")] and out["N1_unitary"] == {"7/10": True, "21/22": False,
                                                                                               "127/110": False}
        and not out["three_halves_weight_of_M(12,11)"] and halves == ["7/2", "45/2"]
        and all(partners[k] == [] for k in partners if F(k) not in (0, F(1, 2)))
        and matching == ["T(0) x [M(0) + M(8)] + T(3/2) x [M(7/2) + M(45/2)]"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# No. 221: V_E8 = sum_mu L_A4,2(mu) x PF5(phi(mu))
# ---------------------------------------------------------------------------------------------------------------------

def e8_level_rank(index=221):
    import itertools
    from .. import data
    from ..standard import blocks
    N = 8
    a, pf, e8 = blocks.block("A4,2"), blocks.block("PF5"), blocks.block("E8,1")
    E8 = e8.series(e8.vacuum(), N)
    vac = data.candidate(221)["characters"][0][:N]
    euler = blocks.euler(N)
    currents = set(map(tuple, a.currents()))
    total, simple, terms = [0] * N, [0] * N, []
    for mu in a.labels():
        partners = [x for x in pf.labels() if (a.h(mu) + pf.h(x)).denominator == 1]
        lab = partners[0]
        k = int(a.h(mu) + pf.h(lab))
        ser = pf.series(lab, N)
        term = ([0] * k + blocks.mul(a.series(mu, N), ser, N))[:N]
        total = [x + y for x, y in zip(total, term)]
        if tuple(mu) in currents:
            simple = [x + y for x, y in zip(simple, term)]
        prim = blocks.mul(ser, euler, N)
        if tuple(mu) == tuple(a.vacuum()):
            bound = None
        elif k == 1:                                    # the top pairs to weight 1: V^mu misses it (V_1 = sl5)
            bound = prim[1]
        else:
            bound = ser[0] if k == 2 else 0
        terms.append({"mu": tuple(mu), "dim": a.series(mu, 1)[0], "weight": k, "bound": bound,
                      "conj": tuple(reversed(mu))})
    l0 = a.series(a.vacuum(), 3)[2]
    target = vac[2] - l0 - 1
    classes = {}
    for t in terms:
        if t["bound"] is not None and t["bound"] > 0:
            classes.setdefault(tuple(sorted([t["mu"], t["conj"]])), []).append(t)
    cls = list(classes.values())
    sols = []
    for xs in itertools.product(*[range(c[0]["bound"] + 1) for c in cls]):
        if sum(x * sum(t["dim"] for t in c) for x, c in zip(xs, cls)) == target:
            sols.append({"+".join(str(t["dim"]) for t in c): x for x, c in zip(xs, cls) if x})
    out = {"e8_identity": total == E8, "vacuum_is_simple_currents": simple == vac, "L0_weight2": l0,
           "weight2_target": target, "self_dual_solutions": sols}
    out["ok"] = bool(total == E8 and simple == vac and sols and all(s_.get("50+50") == 1 for s_ in sols))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# No. 579: gluing along a fusion subcategory of the affine factor
# ---------------------------------------------------------------------------------------------------------------------

def _su2_fusion(k):
    """N_ab^c of A1,k (labels 0..k: twice the spin)."""
    return lambda a, b: [c for c in range(abs(a - b), min(a + b, 2 * k - a - b) + 1, 2)]


def _subcategories(labels, fuse):
    import itertools
    out = []
    rest = [x for x in labels if x != 0]
    for r_ in range(len(rest) + 1):
        for sub in itertools.combinations(rest, r_):
            S = {0, *sub}
            if all(set(fuse(x, y)) <= S for x in S for y in S):
                out.append(sorted(S))
    return out


def commutant_datum_596():
    """The datum of C = Com_V(A1,3) for a VOA V on No. 579, exactly.  Rep A1,3 = F x S (F = {L(0), L(2)} Fibonacci, S = {L(0),
    L(3)} pointed); V is glued from A1,3 and C along S, so Rep V = F x Q with Q the centralizer of F in Rep V (the datum of the
    candidate) and Rep C = Q x S^rev ((I4)(a)).  Computed from the fusion rules and twists of the candidate's record: the
    Fibonacci objects of twist h(L(2)) (the image of F), Q = their centralizer (trivial double braiding, exact), the split
    rank 2 |Q|; Q x S^rev (twist -h(L(3))) matched with B12-00631 by fusion rules and twists; and the invertible objects of
    Q (only the unit: the extension of A1,3 x C is by the one non-trivial invertible module of C, that of S^rev)."""
    from .. import data
    from ..standard import blocks, modular
    d = data.datum(data.candidate(579)["atlas_id"])
    N, h = data.fusion_tensor(d), _twists(d)
    A = blocks.block("A1,3")
    hA = {l[0]: F(A.h(l)) for l in A.labels()}
    conj = data.conjugation(d)
    out = []
    for t in [t for t in _fibonacci_objects(N) if h[t] == hA[2] % 1]:
        Q = _centralizer(N, h, [0, t])
        V = _product(N, h, Q, Z2_FUSION, [F(0), (-hA[3]) % 1], [0, 1])
        inv = [x for x in Q if sum(N[x][conj[x]]) == 1]
        out.append({"fibonacci_object": t, "Q": Q, "closed": _closed(N, Q), "split": 2 * len(Q) == len(h),
                    "B12-00631": modular.record_bijection(V, "B12-00631"), "invertibles_of_Q": inv})
    ok = bool(out) and all(x["closed"] and x["split"] and x["B12-00631"] is not None and x["invertibles_of_Q"] == [0] for x in out)
    return {"datum": d["atlas_id"], "choices": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in x.items()} for x in out],
            "datum_of_C": "B12-00631" if ok else None, "ok": ok}


def glued_datum_468():
    """The datum of E_ij (No. 454), exactly: Rep V (the candidate's record) is Fib(2/5) x Fib(2/5) x R with R the centralizer
    of its two Fibonacci objects; Rep C = Rep V x Rep(F4,1)^rev = R x F1 x F2 x F3 (all three of twist 2/5), and gluing C with
    D = Ex(A1,8) along two of them leaves Rep E_ij = R x Fib(2/5).  Computed: the Fibonacci objects (twist 2/5, two), R (rank
    3, closed, 4 |R| = rank), R x Fib(2/5) matched with the datum of No. 45 by fusion rules and twists."""
    from .. import data
    from ..standard import modular
    d = data.datum(data.candidate(454)["atlas_id"])
    N, h = data.fusion_tensor(d), _twists(d)
    fib = _fibonacci_objects(N)
    R = _centralizer(N, h, [0] + fib)
    V = _product(N, h, R, FIB_FUSION, [F(0), F(2, 5)], [0, 1])
    target = data.candidate(45)["atlas_id"]
    pi = modular.record_bijection(V, target)
    out = {"datum": d["atlas_id"], "fibonacci_objects": fib, "fibonacci_twists": [str(h[t]) for t in fib], "R": R,
           "R_twists": [str(h[x]) for x in R], "target": target, "bijection": list(pi) if pi is not None else None}
    out["ok"] = bool(len(fib) == 2 and all(h[t] == F(2, 5) for t in fib) and len(R) == 3 and 4 * len(R) == len(h)
                     and _closed(N, R) and pi is not None)
    return out


def subcategory_gluing(index=579):
    from .. import data
    from ..standard import blocks
    from . import inputs, recorded
    cand = data.candidate(579)
    d = data.datum(cand["atlas_id"])
    inv = _invertibles(d)
    A = blocks.block("A1,3")
    hA = {l[0]: A.h(l) for l in A.labels()}
    fA = _su2_fusion(3)
    # B2,1 = so(5)_1: modules 0, v, sigma with the Ising fusion rules
    hB = {0: F(0), 1: F(1, 2), 2: F(5, 16)}
    fB = lambda x, y: {(0, 0): [0], (0, 1): [1], (0, 2): [2], (1, 1): [0], (1, 2): [2], (2, 2): [0, 1]}[tuple(sorted((x, y)))]  # noqa: E731

    def analyse(labels, fuse, h):
        invs = [x for x in labels if all(len(fuse(x, y)) == 1 for y in labels)]          # the simple currents
        res = []
        for S in _subcategories(labels, fuse):
            cent = [j for j in invs if j not in S and all(
                (h[fuse(j, y)[0]] - h[j] - h[y]) % 1 == 0 for y in S if len(fuse(j, y)) == 1)]
            res.append({"subcategory": S, "invertibles_centralizing_outside": cent})
        return res
    subA = analyse(list(range(4)), fA, hA)
    subB = analyse([0, 1, 2], fB, hB)
    resA, resB = _residue(579, ["A1,3"], all_occur=True), _residue(579, ["B2,1"])
    n1 = cand["characters"][0][1]
    dim_C1 = n1 - 3                                           # Com_{V_1}(sl2) for V_1 = A1,3 + A2,1 + u(1)
    survA = [r_ for r_ in resA if r_["survives"]]
    dC = commutant_datum_596()                                 # the datum of C, exactly: B12-00631
    cands = [x["index"] for x in data.candidates() if x["atlas_id"] == dC["datum_of_C"] and F(x["c"]) == F(59, 13)
             and x["characters"][0][1] == dim_C1]
    with_alg = [i for i in cands if any(al["algebra"] == ["A2,1", "u(1)^1"] for al in inputs.admissible_algebras(i)["algebras"])]
    target = with_alg[0] if len(with_alg) == 1 else None
    rec_t = recorded(target) if target else {}
    inv_t = _invertibles(data.datum(data.candidate(target)["atlas_id"])) if target else []
    out = {"invertibles_of_datum": inv, "A1,3": subA, "B2,1": subB,
           "residue_A1,3_all": [{"p": r_["p"], "survives": r_["survives"], "dim_C1": (r_["vacuum"] or [None, None])[1]} for r_ in resA],
           "residue_B2,1_all": resB, "dim_C1_required": dim_C1, "candidates_c_59/13_n1": cands,
           "with_A2,1+u(1)": with_alg, "target_classification": {k: rec_t.get(k) for k in ("n_voas", "method")},
           "invertibles_of_target": inv_t, "datum_of_C": dC}
    byA = {tuple(x["subcategory"]): x["invertibles_centralizing_outside"] for x in subA}
    byB = {tuple(x["subcategory"]): x["invertibles_centralizing_outside"] for x in subB}
    out["ok"] = bool(
        dC["ok"] and inv == [0] and set(byA) == {(0,), (0, 2), (0, 3), (0, 1, 2, 3)} and byA[(0,)] and byA[(0, 2)]
        and not byA[(0, 3)] and all(r_["vacuum"][1] != dim_C1 for r_ in survA) and resA
        and set(byB) == {(0,), (0, 1), (0, 1, 2)} and byB[(0,)] and resB == []
        and with_alg == [459] and rec_t.get("n_voas") == 1 and len(inv_t) == 2)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# No. 454: the mirror extension
# ---------------------------------------------------------------------------------------------------------------------

def mirror_gluing(index=454):
    from .. import data
    from ..standard import blocks
    from . import recorded
    cand = data.candidate(454)
    parts = _residue(454, ["F4,1"])
    F4, A8 = blocks.block("F4,1"), blocks.block("A1,8")
    c_C = F(cand["c"]) - F4.c
    c_E = A8.c + c_C
    c45 = data.candidate(45)
    on45 = [x["index"] for x in data.candidates() if x["atlas_id"] == c45["atlas_id"] and F(x["c"]) == c_E]
    # the datum of No. 45 is Fib(2/5) x PSU(2)_5: its spins are the sums of {0, 2/5} and {j(j+2)/28 : j = 0, 2, 4}
    fib, psu = [F(0), F(2, 5)], [F(j * (j + 2), 28) for j in (0, 2, 4)]
    spins = sorted((x + y) % 1 for x in fib for y in psu)
    d45 = data.datum(c45["atlas_id"])
    rec45 = recorded(45)
    out = {"residue_F4,1_all": parts, "c_C'": str(c_C), "c_E'": str(c_E), "candidates_on_datum_of_45_at_c_E'": on45,
           "spins_45": [str(x) for x in sorted(F(h) % 1 for h in d45["spins"])], "spins_fib_x_psu5": [str(x) for x in spins],
           "dim_E'_1": 3 + 3, "n_1_45": c45["characters"][0][1], "classification_45": rec45.get("n_voas")}
    # the levels k1 + k2 = 8 of the currents of E': the coset Virasoro vector e of the diagonal A1,8 in A1,k1 x A1,k2 lies in
    # C' = Com(F4,1, V), whose weight-two space is C omega (the vacuum function of the single principal part: 1 + 0 q + 1 q^2);
    # so e = omega and c(e) = c(C'), which only (3, 5) gives
    vac = parts[0]["vacuum"] if len(parts) == 1 else []
    cA = lambda k: F(3 * k, k + 2)                                              # noqa: E731
    ce = {f"{k},{8 - k}": cA(k) + cA(8 - k) - cA(8) for k in (1, 2, 3, 4)}
    out["vacuum_C'"] = vac
    out["c(e)"] = {k: str(v) for k, v in ce.items()}
    out["levels"] = [k for k, v in ce.items() if v == c_C]
    out["datum_E"] = glued_datum_468()                         # R x Fib(2/5) = the datum of No. 45, exactly
    out["ok"] = bool(out["datum_E"]["ok"] and len(parts) == 1 and parts[0]["survives"] and parts[0]["rows_reproduced"]
                     and c_E == F(138, 35)
                     and list(vac[:3]) == [1, 0, 1] and out["levels"] == ["3,5"]
                     and on45 == [45] and sorted(F(h) % 1 for h in d45["spins"]) == spins
                     and out["n_1_45"] == 6 and rec45.get("n_voas") == 1)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Nos. 198, 368, 369: the searches of voaclass.classify.searches
# ---------------------------------------------------------------------------------------------------------------------

def virasoro_searches(index):
    """The current algebras left, the forced spectra (computed), and the shipped results of the searches for e, b and a
    (recomputed by `python -m voaclass.classify.searches`)."""
    from . import inputs, searches, spectra
    alg = sorted(sorted(a["algebra"]) for a in inputs.admissible_algebras(index)["algebras"])
    expected = {198: [["A1,12", "A2,1"], ["A2,1", "u(1)^3"], ["B2,1", "u(1)^1"]], 369: [["u(1)^2"]]}
    out = {"admissible": alg, "forced_spectra": spectra.verify()["ok"], "record": "data/classify/structure/searches.json",
           "searches": {name: {k: v for k, v in searches.record(name).items() if k not in ("list", "point")}
                        for name in searches.OF[index]}}
    out["ok"] = out["forced_spectra"] and alg == expected.get(index, alg) and all(r["ok"] for r in out["searches"].values())
    if index == 198:
        out["residue_B2,1"] = [r["survives"] for r in _residue(198, ["B2,1"])]
        out["ok"] = out["ok"] and not any(out["residue_B2,1"])
    return out


# ---------------------------------------------------------------------------------------------------------------------

_RUN = {"e7_twin": e7_twin, "a24_frame": a24_frame, "sp6_pair": sp6_pair, "d4_commutant": d4_commutant,
        "d5_frame": d5_frame, "e8_level_rank": e8_level_rank, "subcategory_gluing": subcategory_gluing,
        "mirror_gluing": mirror_gluing, "virasoro_searches": virasoro_searches}

QUOTED = {
    "e7_twin": ["the gluing principle: every VOA on No. 135 is Com_{V_E8}(iota W) for W = Com_{V_E8}(Ex(A1,1 x A1,15)), "
                "the embedding of No. 133's specification: condition (D) (commutants.verify(133)), so Com(W) = P, the VOA of "
                "No. 136, whose datum is computed exactly and is B08-00138 (modular.match(136)); Hypothesis commutant for W, "
                "so Rep W = (Rep P)^rev; W_1 = A1,24 (computed in `partner`)", "V_1 = A1,1 + u(1); the A1,1 is a long-root sl2 of e8, so "
                "iota(A1,24) lies in its centralizer e7", "Dynkin: the sl2 of index 24 in e7 is one class (characteristic "
                "0002000); here its centralizer, the sl2 of index 15, is built from its characteristic 0000200 and the "
                "index-24 sl2 recovered as the centralizer of that", "the conformal vector of iota(W) is omega_s + b, and V "
                "is determined by b; the solution b = omega_U - omega_A1,15 gives No. 136"],
    "a24_frame": ["the gluing principle: every VOA on No. 578 is Com_{V_E8}(iota W), W the gluing of M(5,4) and M(13,12)_E6 "
                  "(standard.gluing): the product of the centralizers of the Ising parts has the fusion rules and twists of "
                  "B12-01261 (computed in `partner`); W_2 spanned by two idempotents a, b (central charges 7/10, 25/26)", "V_1 = A2,4",
                  "Minchenko: sl3 of index 4 is one class in e8 (here the diagonal of four orthogonal regular A2)",
                  "x is a current of t2 fixing b, from the module of weight 2/5 paired with the W-module of weight 3/5 = "
                  "3/5 + 0; no t2-invariant b exists (computed), so x lies on one of three lines of t2"],
    "sp6_pair": ["the partner W = Com_{V_E8}(Ex(A1,36)): condition (D) (commutants.verify(330)), so Com(W) is the model "
                 "Ex(A1,36), the VOA of No. 329, whose datum is computed exactly and is B11-00042 (modular.match(332)); "
                 "Hypothesis commutant for W (computed in `partner`)",
                 "the reduction of No. 328 to F4,1: V = A1,1 x C extended, (C, R) a dual pair in C3,1 = Com_{F4,1}(A1,1), "
                 "V determined by the conformal vector e of C", "R is the same for every V; its canonical Virasoro vector b "
                 "(central charge 252/185, omega_C3,1 - omega_A1,35 for A1,36 in A1,1 x A1,35) has kernel one line C x on sp6 (paper; the "
                 "spectrum shipped as spectrum_b), and no "
                 "larger torus fixes b", "V_1 = A1,1"],
    "d4_commutant": ["V_1 = D4,1 and the datum has no simple currents, so V = sum_a D4^(a) x C_a over all four modules", "the datum determines the category of G2,3 (voaclass.gluing.category): 1 + b is a commutative algebra, V + V_b = V_E6, "
                     "so C lies in V_{sqrt2 A2}", "the lowest weight n0 of C / <t_1, t_2, t_3> satisfies (21/20) n0 <= 3 "
                     "x 3/2, so n0 <= 4: equal dimensions through weight 5 give C = <t_1, t_2, t_3>", "the extension by "
                     "the three fermions is unique up to the triality of D4,1", "No. 375: the ideals of the 81 currents "
                     "containing so8 and sl2 have level 1, so V + V_b = E6,1 x A1,1", "No. 376: the semion reduction "
                     "(Proposition 'semion and fermion reductions' (a)); a root sl2 of so8 is unique up to automorphisms",
                     "No. 549: rank-two categories are determined by their modular data; g2 in so8 of index 1 (7 + 1) is "
                     "unique up to automorphisms"],
    "d5_frame": ["V_1 = D5,1 and the datum has no simple currents, so all four D5,1-modules occur",
                 "C_2 is a two-dimensional commutative algebra with a positive form: omega = e1 + e2", "the Jacobi "
                 "identity for G, G, G puts the fermion G in one factor (N = 1 algebra of that central charge)",
                 "Dong-Lin: the unitary VOAs of central charge 21/22 containing L(21/22, 0) are L(21/22, 0) and M_E",
                 "the gluing with D5,1 is fixed up to the outer automorphism of so10"],
    "e8_level_rank": ["the Lagrangian algebra: the objects of weights 0, 6/7, 2/7 form a modular subcategory of rank 3 "
                      "(Mueger), unitary modular categories of rank 3 are classified (Rowell-Stong-Wang), so V lies in "
                      "V_E8", "sl5 of index 2 in e8 is the diagonal of A4 x A4, one class", "level-rank duality "
                      "Com(A4,2) = PF5", "the parafermion currents generate PF5"],
    "subcategory_gluing": ["Hypothesis commutant: C = Com_V(U) is strongly rational; D = Com_V(C) = U (no module of positive "
                           "integral weight)", "Creutzig-Kanade-McRae: V = sum over a fusion subcategory U' of "
                           "L(lambda) x C_tau(lambda); invertible objects of Rep(U) centralizing U' but not in U' give "
                           "non-trivial invertible objects of Rep(V)", "B2,1 with U' = {0, v}: a faithful Z_2-grading of "
                           "Rep(V) needs a non-trivial invertible object", "the extension of A1,3 x C by (3, s) is unique",
                           "No. 459 has exactly one VOA (Section 'Reduction to a classified candidate'; data)"],
    "mirror_gluing": ["V_1 = F4,1; the datum has no object of the category of F4,1, so both F4,1-modules occur",
                      "D = A1,8 + L(8) has the category Fib(3/5)^2; gluing two Fibonacci factors of C' with D gives a VOA "
                      "on the datum of No. 45", "No. 45 has exactly one VOA, Ex(A1,3 x A1,5) (data); C' is the "
                      "commutant of the diagonal A1,8 in it, and Aut(C') is transitive on its three Fibonacci factors (paper)"],
    "virasoro_searches": ["the gluing principle and the reduction to Com_U(e) (the partner forces H = V_E8 x V_E8); Hypothesis "
                          "commutant for the partner; the spectra of e, a and b are computed by voaclass.classify.spectra",
                          "the conditions on the stabilizing torus (paper, Lemma 'flow')"],
}


def classify(index, identified=True):
    """The classification of candidate `index` by its structure computation (one of CANDIDATES; any other candidate is
    returned "open").  The count is an upper bound; the candidate is identified, so 1 is exact."""
    t0 = time.time()
    arg = ARGUMENTS.get(index)
    if arg is None or arg not in _RUN:
        return {"status": "open", "why": "not a candidate of the structure computations", "seconds": 0.0}
    steps = _RUN[arg](index)
    res = {"argument": arg, "steps": steps, "quoted": QUOTED[arg]}
    if not steps["ok"]:
        return {**res, "status": "open", "why": "a step of the argument fails", "seconds": round(time.time() - t0, 2)}
    if not identified:
        return {**res, "status": "open", "why": "at most one VOA; existence is the identification",
                "seconds": round(time.time() - t0, 2)}
    return {**res, "status": "classified", "n_voas": 1, "seconds": round(time.time() - t0, 2)}
