"""Group O of the classification: orbifold methods (paper, Section "Classification", subsection "Orbifold methods").

Twisted doubles at c = 8 (Nos. 142, 143, 164).  This is an alternative argument: the recorded method of these three is L
(voaclass.classify.lattice), and the argument below quotes the category of the identified V_E8^{S_3} (an identification that
uses Hypothesis atlas), which L does not.  The datum (rank 8, global dimension 36, central charge 8) is that of the
identified VOA V_E8^{S_3}, whose category is a twisted double D^w(S_3) (Dong-Ng-Ren).  If the datum determines the category, so is the
category of every VOA V on it, and the canonical Lagrangian algebra gives an extension of V with trivial module
category (Kirillov-Ostrik; Huang-Kirillov-Lepowsky), which is V_E8 (Dong-Mason), and V = V_E8^G for a subgroup G = S_3 of
Aut V_E8 = E_8(C) (Dong-Ren-Xu, Dong-Ng-Ren).  The characters of V_E8^G depend only on the classes of an element sigma of
order 3 and an involution tau of G, and conjugate subgroups give isomorphic orbifolds.  Which pairs of classes occur, and
how often, follows from Cartan's classification of involutions (`S3_CENTRALIZERS`): with sigma fixed, tau inverts sigma, so
it swaps the two eigenspaces of sigma on e8 other than the centralizer c(sigma) (trace 0 there) and restricts to an
involution of c(sigma) of the outer type forced by the representation of c(sigma) on those eigenspaces; its trace on e8 is
2 dim c(sigma)^tau - dim c(sigma), which must be the trace 24 (2A) or -8 (2B) of an involution of E_8(C).  The involutions of
c(sigma) of one fixed-point type in the coset of tau are one class under the connected group C(sigma) (Cartan), and two lifts
of one restriction differ by a power of sigma, which is a conjugation by a power of sigma: each admissible type is one class
of subgroups S_3.  Computed here: the traces of every type (the realized pairs, `s3_pairs`), the eight characters of
V_E8^{S_3} for every realized pair (voaclass.lattices.e8, exact theta series), and the pairs that reproduce the candidate.

Inverse orbifolds (Nos. 197, 394, 488).  Let V be a VOA on the candidate and sigma = exp(2 pi i h(0)) an automorphism of
prime order n, h in a Cartan subalgebra of V_1, chosen for each admissible current algebra by `sigma_cases` (the centre of
SU(3) for A_{2,k}; an element of the torus of the u(1) part; for A_{1,1} + ... + u(1)^r, r >= 2, one of two elements of
type 0, by a quadratic form argument).  The datum has no invertible object other than the vacuum, so the sigma^a-twisted
modules are the Li flows Delta(a h) M of the V-modules and Rep V^sigma = B (x) Z(Vec_{Z_n}^w), B the category of V and w the
type of sigma, w = n^2 (h, h)/2 mod n (Etingof-Nikshych-Ostrik; Li).  The characters X_(i; a, b) of V^sigma (V-module i,
twist a, eigenvalue b) form a weight-0 vector-valued modular function for rho_V (x) rho_{D^w(Z_n)} (`DoubleBlock`,
`OrbifoldRep`), determined by its principal part p.  Necessary conditions on p:

  (U)  sum_b p(i; 0, b) = the leading coefficient of the V-module i (in the convention h mod 1);
  (Z)  p = 0 on every polar component of integral weight other than the vacuum (unitarity);
  (R)  the residue equations from the weight-2 forms of the dual representation;
  (O)  for w = 0: V // sigma = sum_a (i; a, 0) is a VOA on the same datum, so by completeness its characters are those of a
       candidate T on the datum (up to an automorphism of the datum): sum_a p(i; a, 0) = the leading coefficient of T_i;
  (P)  the continuation of p has non-negative integral coefficients;
  (T)  sum_b X_(i; 0, b) are the characters of V, sum_a X_(i; a, 0) those of T;
  (F)  the coefficient of q^1 in X_(0; 0, 0) is dim (V^sigma)_1, the number of currents fixed by sigma.

(R) is used in ball arithmetic (voaclass.residue.certified: the forms certified by voaclass.vvmf.certify at 256 bits, their
constant terms enclosed in balls, nothing rounded): every integer point of (U), (Z), (O), the ball inequalities of (R) and
p >= 0 is found by exact interval propagation over the rationals (`integer_points`; these constraints alone bound every
unknown, no bound from the candidate is used), a certified superset of the true solutions.  (P), (T), (F) are read off the
certified enclosures of the continuation (coefficients through q^10).  For w != 0 there is no orbifold and (O) is dropped:
if no p satisfies the others, sigma is not of type w.

The surviving (T, p): an excluded T carries no VOA; otherwise T is classified (recursively, voaclass.classify), and V is the
orbifold of the VOA of T by the dual automorphism g, of order n, with (V // sigma)^g = V^sigma: its class is fixed by the
fixed-point vacuum character X_(0; 0, 0) (`dual_classes`), its fixed-point Lie algebra V^sigma_1 has the rank of V_1, and the
orbifold of a VOA by a cyclic group of type 0 is unique (van Ekeren-Moeller-Scheithauer).  Per admissible algebra the count
is the sum over the cases of sigma (each V falls under one) and the surviving (T, p) of (VOAs on T) x (matching classes of g).

    classify(index, identified=True)  -> {"status", "n_voas", "argument", "why", ...}
    twisted_double(index)             -> the argument for Nos. 142, 143, 164
    inverse_orbifold(index)           -> the argument for Nos. 197, 394, 488
"""
import collections
import functools
import itertools
import math
import time
from fractions import Fraction as F

from .. import data
from ..residue import blocks, certified, principal, representation

ARGUMENT = {"double": "holomorphic extension of a twisted double", "inverse": "inverse orbifold"}

# ---------------------------------------------------------------------------
# twisted doubles at c = 8
# ---------------------------------------------------------------------------

# Per class of elements sigma of order 3 of E_8(C): the centralizer c(sigma) (its dimension), and the fixed-point
# subalgebras of the involutions of c(sigma) that an involution tau inverting sigma can induce (Cartan's classification;
# dimensions).  tau maps the eigenspace of sigma for w to that for w^2, the dual representation of c(sigma), which fixes the
# outer type on each simple factor, and tau is -1 on a u(1) factor (it inverts sigma = exp(2 pi i x(0)), x in that u(1)).
#   3A  sl9:          Lambda^3 C^9 -> dual: outer;  sl_n outer involutions have fixed points so(n) (n odd: no sp)
#   3B  e6 + sl3:     (27, 3) -> (27*, 3*): outer on both;  e6: f4, sp(8);  sl3: so(3)
#   3C  e7 + u(1):    56 is self-dual: any involution of e7 (or the identity): e7, e6 + u(1), sl8, so(12) + sl2
#   3D  so(14) + u(1): the two half-spin representations are exchanged: outer, fixed so(p) + so(14 - p), p odd
S3_CENTRALIZERS = {
    "3A": {"dim": 80, "types": {"so(9)": 36}},
    "3B": {"dim": 86, "types": {"f4 + so(3)": 52 + 3, "sp(8) + so(3)": 36 + 3}},
    "3C": {"dim": 134, "types": {"e7": 133, "e6 + u(1)": 79, "sl8": 63, "so(12) + sl2": 69}},
    "3D": {"dim": 92, "types": {"so(13)": 78, "so(3) + so(11)": 3 + 55, "so(5) + so(9)": 10 + 36,
                                "so(7) + so(7)": 21 + 21}},
}
INVOLUTION_TRACE = {24: "2A", -8: "2B"}          # trace on e8 = 2 dim(centralizer) - 248: 136 (E7 A1), 120 (D8)


def s3_pairs():
    """{(sigma class, tau class): [fixed-point types of tau on c(sigma)]} for the realized pairs, and the types rejected
    (trace on e8 not that of an involution).  The trace of tau on e8 is 2 dim c(sigma)^tau - dim c(sigma) (tau swaps the two
    other eigenspaces of sigma)."""
    pairs, rejected = collections.defaultdict(list), []
    for s, info in S3_CENTRALIZERS.items():
        for name, fixed in info["types"].items():
            tr = 2 * fixed - info["dim"]          # also for 3C, 3D: the u(1) of c(sigma) is not fixed (contributes -1)
            cls = INVOLUTION_TRACE.get(tr)
            if cls is None:
                rejected.append({"sigma": s, "type": name, "trace": tr})
            else:
                pairs[(s, cls)].append(name)
    return dict(pairs), rejected


def _s3_modules(sigma, tau, n):
    from ..lattices import e8
    reps = e8.class_representatives()
    return [(F(h), tuple(int(x) for x in ser[:n])) for h, ser, _ in e8.s3_orbifold_modules(reps[sigma], reps[tau], n)]


def twisted_double(index):
    """Nos. 142, 143, 164: every realized pair of classes (3X, 2Y), its eight characters, and the pairs reproducing the
    candidate (as a multiset of (lowest weight, 16 coefficients)).  One class of subgroups S_3 per realized type."""
    cand = data.candidate(index)
    d = data.datum(cand["atlas_id"])
    if F(cand["c"]) != 8 or d["rank"] != 8:
        return {"status": "open", "why": "not a datum of rank 8 at c = 8"}
    dims = data.quantum_dimensions(d)
    D2 = sum((x * x for x in dims), dims[0] * 0)
    if not D2.contains(36):
        return {"status": "open", "why": "global dimension is not 36 (not a twisted double of S_3)"}
    n = len(cand["characters"][0])
    want = collections.Counter((F(h), tuple(ch)) for h, ch in zip(cand["h"], cand["characters"]))
    pairs, rejected = s3_pairs()
    hits, tried = [], []
    for (s, t), types in sorted(pairs.items()):
        got = collections.Counter(_s3_modules(s, t, n))
        ok = got == want
        tried.append({"sigma": s, "tau": t, "types": types, "classes": len(types), "matches": ok})
        if ok:
            hits.append((s, t, len(types)))
    n_voas = sum(k for _, _, k in hits)
    out = {"argument": ARGUMENT["double"], "pairs": tried, "rejected_types": rejected,
           "matches": [f"({s}, {t})" for s, t, _ in hits], "n_voas": n_voas}
    if n_voas == 0:
        out.update(status="open", why="no realized pair of classes reproduces the candidate")
    else:
        out.update(status="classified", why=f"V = V_E8^S3 with classes {out['matches']}, {n_voas} class(es) of S_3")
    return out


# ---------------------------------------------------------------------------
# inverse orbifolds: the representation rho_V (x) rho_{D^w(Z_n)}
# ---------------------------------------------------------------------------

class DoubleBlock:
    """The twisted double D^w(Z_n) (n prime, w in Z_n) as the block U of voaclass.residue.representation.CommutantRep, which
    builds rho_V (x) conj(rho_U) with exponents (h_i - h_U) mod 1 - (c - c_U)/24.  Labels (a, b) (twist a, eigenvalue b),
    weights h(a, b) = a b / n + w a^2 / n^2 and S_{(a,b),(a',b')} = e(-(a b' + a' b)/n - 2 w a a' / n^2) / n (a, a' in
    0 .. n-1; for w != 0 the pointed category on Z_{n^2} with q(k) = w k^2 / n^2 when n is odd, the product of a semion and
    an anti-semion when n = 2).  The block stores the complex conjugates (h_U = -h, S_U = conj S, c_U = 0), so that the
    product is rho_V (x) rho_D.  series(label, m): the character of the factor that multiplies X_(i; a, b) in the module i
    of V, 1 for the untwisted labels (a = 0) and 0 for the twisted ones (used by the reassembly)."""

    def __init__(self, n, w=0):
        self.n, self.w = n, w % n
        self.labels = [(a, b) for a in range(n) for b in range(n)]
        self.hD = [(F(a * b, n) + F(self.w * a * a, n * n)) % 1 for a, b in self.labels]
        self.h = [(-x) % 1 for x in self.hD]
        self.c = F(0)
        self.vacuum = 0
        if self.w == 0:
            self.conj = [self.labels.index(((-a) % n, (-b) % n)) for a, b in self.labels]
        elif n == 2:
            self.conj = list(range(4))
        else:                                       # Z_{n^2}: k = a + n m, b = 2 w m mod n; -k has twist -a mod n
            def k_of(a, b):
                m = (b * pow(2 * self.w, -1, n)) % n
                return (a + n * m) % (n * n)

            def lab_of(k):
                a = k % n
                m = ((k - a) // n) % n
                return (a, (2 * self.w * m) % n)
            self.conj = [self.labels.index(lab_of((-k_of(a, b)) % (n * n))) for a, b in self.labels]
        self._S = {}

    def S(self, prec):
        from flint import acb, fmpq
        if prec not in self._S:
            n, w = self.n, self.w
            with blocks.working_precision(prec + 32):
                self._S[prec] = [[acb.exp_pi_i(acb(fmpq(2 * ((a * b2 + a2 * b) * n + 2 * w * a * a2), n * n))) / n
                                  for (a2, b2) in self.labels] for (a, b) in self.labels]      # conj S = e(+...)
        return self._S[prec]

    def series(self, label, m):
        a, _ = self.labels[label]
        return ([1] if a == 0 else [0]) + [0] * (m - 1)


class OrbifoldRep(representation.CommutantRep):
    """rho_V (x) rho_{D^w(Z_n)} at the central charge of the candidate (the constructor of CommutantRep with a DoubleBlock;
    c' = c).  Components (i, x), x a label (a, b) of the double; rows: orbits under the simultaneous conjugation."""

    def __init__(self, atlas_id, c, n, w=0):
        self.atlas_id, self.c = atlas_id, F(c)
        self.datum = data.datum(atlas_id)
        U = self.U = DoubleBlock(n, w)
        self.cp = self.c
        self.hV = [F(x) for x in self.datum["spins"]]
        self.conjV = data.conjugation(self.datum)
        P, nU = self.datum["rank"], len(U.labels)
        self.comps = [(i, a) for i in range(P) for a in range(nU)]
        self.index = {ca: k for k, ca in enumerate(self.comps)}
        self.conj = [self.index[(self.conjV[i], U.conj[a])] for (i, a) in self.comps]
        cls, self.row_of = {}, []
        for k in range(len(self.comps)):
            self.row_of.append(cls.setdefault(min(k, self.conj[k]), len(cls)))
        self.R = len(cls)
        self.rep = [self.row_of.index(r) for r in range(self.R)]
        self.size = [self.row_of.count(r) for r in range(self.R)]
        self.w = [(self.hV[i] - U.h[a]) % 1 for (i, a) in self.comps]
        self.exps = [x - self.cp / 24 for x in self.w]
        self.polar = [r for r in range(self.R) if self.exps[self.rep[r]] <= 0]
        self.vac = self.row_of[self.index[(0, U.vacuum)]]
        self.integral = [r for r in self.polar if r != self.vac and self.w[self.rep[r]] == 0]
        self._S = {}

    def rows_of(self, i, twist=None, eigen=None):
        """The rows (with multiplicity, one per component) of the components (i; a, b) with a = twist or b = eigen."""
        out = []
        for x, (a, b) in enumerate(self.U.labels):
            if (twist is None or a == twist) and (eigen is None or b == eigen):
                out.append(self.row_of[self.index[(i, x)]])
        return out


@functools.lru_cache(maxsize=None)
def orbifold_rep(atlas_id, c, n, w=0):
    return OrbifoldRep(atlas_id, F(c), n, w)


N_FORMS = 10              # levels of the weight-2 certificate (only the constant terms are used)
N_FUNCTIONS = 12          # levels of the weight-0 certificate: coefficients 0 .. N_FUNCTIONS - 1 are enclosed
PREC = 256


@functools.lru_cache(maxsize=None)
def equations(atlas_id, c, n, w=0, N2=N_FORMS, prec=PREC):
    """(rep, eqs): rho_V (x) rho_{D^w(Z_n)} and its certified residue equations (voaclass.residue.certified.equation_balls:
    the number of weight-2 forms of the dual representation from the dimension formula, the certified basis with unit free
    values, their constant terms on the polar rows in balls, a certified non-singular minor of full rank).  The relations
    S^2 = C, (S T)^3 = S^2 of both factors are checked in balls first."""
    rep = orbifold_rep(atlas_id, str(F(c)), n, w)
    if rep.check_relations(128) > 1e-30:
        raise ArithmeticError("(S, T) is not a representation of SL(2, Z)")
    eqs = certified.equation_balls(rep, N=N2, prec=prec)
    if not eqs["certified"]:
        raise ArithmeticError(f"the weight-2 forms are not certified: {eqs.get('certificate')}")
    return rep, eqs


@functools.lru_cache(maxsize=None)
def certificates(atlas_id, c, n, w=0, N2=N_FORMS, N0=N_FUNCTIONS, prec=PREC):
    """(rep, eqs, kcert): `equations` and the certified weight-0 functions determined by their values at eqs["free_polar"]
    (voaclass.residue.certified.functions_certificate), whose enclosures give the continuations."""
    rep, eqs = equations(atlas_id, c, n, w, N2, prec)
    kc = certified.functions_certificate(rep, eqs, N=N0, prec=prec)
    if not kc["certified"]:
        raise ArithmeticError(f"the weight-0 functions are not certified: {certified._public(kc)}")
    return rep, eqs, kc


# ---------------------------------------------------------------------------
# the integer points: exact interval propagation
# ---------------------------------------------------------------------------

def _frac(x):
    """An arb as the exact rational of its midpoint and radius: (mid, rad)."""
    m, e = x.mid().man_exp()
    r, f = x.rad().man_exp()
    to = lambda a, b: F(int(a)) * F(2) ** int(b)               # noqa: E731
    return to(m, e), to(r, f)


def ball_inequalities(eqs, rep, free):
    """The residue equations sum_r m_(t, r) p_r = 0 (balls m, p_vac = 1, p_r = 0 off `free`) as exact linear inequalities on
    the unknowns `free` that every non-negative solution satisfies: for the real and the imaginary part,
    |sum_r mid_r p_r + mid_vac| <= sum_r rad_r p_r + rad_vac.  [(coefficients {position: Fraction}, bound)] meaning
    sum c_j x_j <= bound."""
    pos = {r: j for j, r in enumerate(free)}
    out = []
    lines = [[getattr(z, part) for z in row] for row in eqs["matrix"] for part in ("real", "imag")]
    for line in lines:
        mid, rad, const_m, const_r = {}, {}, F(0), F(0)
        for z, r in zip(line, rep.polar):
            m, d = _frac(z)
            if r == rep.vac:
                const_m, const_r = m, d
            elif r in pos:
                mid[pos[r]], rad[pos[r]] = m, d
        out.append(({j: mid[j] - rad[j] for j in mid}, -const_m + const_r))        # sum mid p <= -mid0 + rad0 + sum rad p
        out.append(({j: -mid[j] - rad[j] for j in mid}, const_m + const_r))        # -(sum mid p) <= mid0 + rad0 + ...
    return out


def _bounding_combination(cons, hi, n_vars):
    """A non-negative combination of the constraints sum c_j x_j <= b in which every unbounded variable has a positive coefficient, so
    that it bounds them all together; None when a linear program finds none.  The multipliers are rounded to rationals and
    used exactly, so the result is a consequence of the constraints whatever the solver does."""
    import numpy as np
    from scipy.optimize import linprog
    free = [j for j in range(n_vars) if hi[j] is None]
    scale = [max([abs(v) for v in c.values()] + [abs(b), 1]) for c, b in cons]
    A = np.array([[float(c.get(j, 0) / t) for j in range(n_vars)] for (c, _), t in zip(cons, scale)])
    m = len(cons)
    want = np.array([1.0 if j in free else 0.0 for j in range(n_vars)])
    res = linprog(np.r_[np.zeros(m), -1], A_ub=np.hstack([-A.T, want[:, None]]), b_ub=np.where(want > 0, 0, 10.0),
                  bounds=[(0, 1)] * m + [(None, None)], method="highs")
    if res.status != 0 or not res.x[-1] > 1e-9:
        return None
    y = [F(float(max(v, 0))).limit_denominator(10 ** 9) / t for v, t in zip(res.x[:m], scale)]
    c = {j: sum((yk * ck.get(j, 0) for yk, (ck, _) in zip(y, cons)), F(0)) for j in range(n_vars)}
    return ({j: v for j, v in c.items() if v}, sum((yk * bk for yk, (_, bk) in zip(y, cons)), F(0)))


def integer_points(n_vars, equalities, inequalities, upper=None, limit=100000):
    """Every integer vector x >= 0 (x_j <= upper[j] when given) with sum c_j x_j = b for (c, b) in `equalities` and
    sum c_j x_j <= b for (c, b) in `inequalities` (c: {position: Fraction}).  Exact: the bounds of each variable are
    tightened from every constraint and the bounds of the others (interval propagation, to a fixed point), then the
    variable with the smallest range is branched on.  ValueError when a variable is unbounded at the root (the constraints
    do not confine it) or when more than `limit` nodes are visited."""
    cons = [(dict(c), F(b)) for c, b in inequalities]
    for c, b in equalities:
        cons.append((dict(c), F(b)))
        cons.append(({j: -v for j, v in c.items()}, -F(b)))
    cons = [({j: F(v) for j, v in c.items() if v}, b) for c, b in cons]
    INF = None
    lo0 = [0] * n_vars
    hi0 = [INF if upper is None or upper[j] is None else int(upper[j]) for j in range(n_vars)]
    out, nodes = [], [0]

    def propagate(lo, hi):
        changed = True
        while changed:
            changed = False
            for c, b in cons:
                # minimum of sum c_j x_j over the box; None when -infinity
                mins, n_inf, inf_j = F(0), 0, None
                for j, v in c.items():
                    if v > 0:
                        mins += v * lo[j]
                    elif hi[j] is None:
                        n_inf += 1
                        inf_j = j
                    else:
                        mins += v * hi[j]
                if n_inf == 0 and mins > b:
                    return False
                for j, v in c.items():
                    if n_inf > 1 or (n_inf == 1 and inf_j != j):
                        continue
                    rest = mins - (v * lo[j] if v > 0 else (0 if hi[j] is None else v * hi[j]))
                    slack = (b - rest) / v                   # v > 0: x_j <= slack; v < 0: x_j >= slack
                    if v > 0:
                        t = math.floor(slack)
                        if hi[j] is None or t < hi[j]:
                            if t < lo[j]:
                                return False
                            hi[j] = t
                            changed = True
                    else:
                        t = math.ceil(slack)
                        if t > lo[j]:
                            if hi[j] is not None and t > hi[j]:
                                return False
                            lo[j] = t
                            changed = True
        return True

    def rec(lo, hi, root=False):
        nodes[0] += 1
        if nodes[0] > limit:
            raise ValueError(f"more than {limit} nodes")
        if not propagate(lo, hi):
            return
        if root and any(h is None for h in hi):
            extra = _bounding_combination(cons, hi, n_vars)
            if extra is not None:
                cons.append(extra)
                if not propagate(lo, hi):
                    return
        if root and any(h is None for h in hi):
            raise ValueError(f"unbounded variables {[j for j, h in enumerate(hi) if h is None]}")
        open_ = [j for j in range(n_vars) if lo[j] != hi[j]]
        if not open_:
            x = list(lo)
            if all(sum(v * x[j] for j, v in c.items()) <= b for c, b in cons):
                out.append(tuple(x))
            return
        k = min(open_, key=lambda j: hi[j] - lo[j])
        for v in range(lo[k], hi[k] + 1):
            l2, h2 = list(lo), list(hi)
            l2[k] = h2[k] = v
            rec(l2, h2)

    rec(list(lo0), list(hi0), root=True)
    return out, nodes[0]


# ---------------------------------------------------------------------------
# inverse orbifolds: principal parts per target, their continuations
# ---------------------------------------------------------------------------

LEVELS = N_FUNCTIONS - 1  # coefficients compared: q^0 .. q^(LEVELS - 1) of every component


def _component_sum(rep, rows, p):
    """(sum over the rows of the free unknowns as {row: multiplicity}, constant from the vacuum row)."""
    coef, const = collections.Counter(), 0
    for r in rows:
        if r == rep.vac:
            const += 1
        elif r in p:
            coef[r] += 1
    return coef, const


def principal_parts(rep, eqs, v_rows, t_rows=None):
    """Every principal part p allowed by (U), (Z), (R) in balls and, when t_rows is given, (O) for the target rows
    (module docstring).  v_rows / t_rows: per object of the datum, the coefficients in the convention h mod 1.
    Returns (free rows, [p as {row: value}], number of nodes)."""
    free = [r for r in rep.polar if r != rep.vac and r not in rep.integral]
    pos = {r: j for j, r in enumerate(free)}
    eq = []
    P = len(rep.hV)
    sums = [(rep.rows_of(i, twist=0), v_rows[i][0]) for i in range(P)]
    if t_rows is not None:
        sums += [(rep.rows_of(i, eigen=0), t_rows[i][0]) for i in range(P)]
    for rows, target in sums:
        if rep.exps[rep.rep[rows[0]]] > 0:
            continue                                                  # not polar: no condition on p
        coef, const = _component_sum(rep, [r for r in rows if r == rep.vac or r in pos], pos)
        if not coef:
            if const != target:
                return free, [], 0
            continue
        eq.append(({pos[r]: F(m) for r, m in coef.items()}, F(target - const)))
    pts, nodes = integer_points(len(free), eq, ball_inequalities(eqs, rep, free))
    return free, [dict(zip(free, pt)) for pt in pts], nodes


def _status(z):
    return certified._integer_status(z)


def judge(rep, eqs, kc, p, v_rows, t_rows, levels=LEVELS):
    """(P) and (T) for one principal part p ({row: value} over the free rows) from the certified enclosure of its
    continuation (and the pivot polar rows of (R)).  Returns {"excluded", "reason", "fixed_vacuum" (X_(0; 0, 0): integers
    where a ball has radius < 1/2, else None), "fixed_q1" (the ball of its coefficient of q^1, for (F)), "max_radius"}."""
    from flint import acb
    from ..vvmf import certify
    full = {**p, rep.vac: 1}
    enc = certify.enclose(kc, {(r, 0): full.get(r, 0) for r in eqs["free_polar"]})
    rec = {"principal_part": {str(r): v for r, v in sorted(p.items()) if v}, "excluded": False, "reason": None}

    def fail(why):
        if not rec["excluded"]:
            rec.update(excluded=True, reason=why)
    for r in eqs["pivot_rows"]:
        if not enc[(r, 0)].contains(acb(full.get(r, 0))):
            fail(f"(R): no function with this principal part (row {r})")
    series = [[enc[(r, m)] for m in range(levels)] for r in range(rep.R)]
    for r in range(rep.R):
        for m in range(levels):
            s = _status(series[r][m])
            if s in ("negative", "not_integral"):
                fail(f"(P): coefficient {m} of row {r} is {s}")
    got = certified.reassemble(rep, series, levels)
    if any(not got[i][m].contains(acb(v_rows[i][m])) for i in range(len(got)) for m in range(levels)):
        fail("(T): sum_b X_(i; 0, b) are not the characters of the candidate")
    if t_rows is not None:
        for i in range(len(rep.hV)):
            tot = [acb(0)] * levels
            for r in rep.rows_of(i, eigen=0):
                tot = [x + y for x, y in zip(tot, series[r])]
            if any(not tot[m].contains(acb(t_rows[i][m])) for m in range(levels)):
                fail("(T): sum_a X_(i; a, 0) are not the characters of the target")
                break
    vac = series[rep.vac]
    rec["fixed_q1"] = vac[1]
    rec["fixed_vacuum"] = [int(z.real.unique_fmpz()) if z.real.rad() < 0.5 and z.real.unique_fmpz() is not None else None
                           for z in vac]
    rec["max_radius"] = max(float(z.real.rad()) for row in series for z in row)
    return rec


def fixed_dimension_is(rec, dim):
    """(F): may the coefficient of q^1 of X_(0; 0, 0) (its ball from `judge`) be dim (V^sigma)_1 = dim?"""
    from flint import acb
    return rec["fixed_q1"].contains(acb(dim))


def _targets(cand):
    """The candidates on the same datum and central charge, each with its distinct relabellings by the automorphisms of
    the datum (rows in the convention h mod 1)."""
    out = []
    for other in data.candidates():
        if other["atlas_id"] != cand["atlas_id"] or F(other["c"]) != F(cand["c"]):
            continue
        rows = principal.candidate_rows(other, LEVELS)
        seen = []
        for perm in principal.automorphisms(cand["atlas_id"]):
            r = [rows[perm[i]] for i in range(len(rows))]
            if r not in seen:
                seen.append(r)
        out.append((other["index"], seen))
    return out


# ---------------------------------------------------------------------------
# the dual automorphism
# ---------------------------------------------------------------------------

def inner_classes(series, rank, m):
    """The conjugacy classes of elements of order m of the adjoint group of g (simple, of type series + rank) by their Kac
    coordinates (s_0, ..., s_r): non-negative, coprime, sum a_i s_i = m (a_i the marks of the highest root, a_0 = 1),
    up to the symmetries of the extended Dynkin diagram from the centre (Kac, Infinite-dimensional Lie algebras, Ch. 8):
    trivial for G2, F4, E8, the rotations of the cycle for A_n.  Returns [(kac, dim of the fixed-point subalgebra)], the
    dimension being rank + 2 #{positive roots alpha = sum c_j alpha_j : sum c_j s_j = 0 mod m}."""
    from .. import affine
    if series not in ("A", "G2", "F4", "E8"):
        raise NotImplementedError(f"the classes of the adjoint group of {series}{rank or ''}")
    rd = affine.root_data(series, rank if series == "A" else None)
    theta = max(rd.pos_roots, key=sum)
    marks = (1,) + tuple(theta)
    seen, out = set(), []
    for s in itertools.product(*[range(m // a + 1) for a in marks]):
        if sum(a * x for a, x in zip(marks, s)) != m or math.gcd(*s) != 1:
            continue
        if series == "A":
            key = min(tuple(s[(j + t) % len(s)] for j in range(len(s))) for t in range(len(s)))
        else:
            key = s
        if key in seen:
            continue
        seen.add(key)
        fixed = sum(1 for c in rd.pos_roots if sum(cj * sj for cj, sj in zip(c, s[1:])) % m == 0)
        out.append((tuple(s), rd.rank + 2 * fixed))
    return out


def _euler(signs, n):
    """prod_{j >= 1} prod_{s in signs} 1/(1 - s q^j), first n coefficients."""
    out = [1] + [0] * (n - 1)
    for j in range(1, n):
        for s in signs:
            for t in range(j, n):
                out[t] += s * out[t - j]
    return out


def a1_d_involutions(k, n):
    """The involutions of A_{1,k}^D = L(0) + L(k) (k = 0 mod 4) up to conjugacy and their fixed-point vacuum characters
    (first n coefficients of q^(-c/24) ...).  Aut = SO(3) x Z_2: an automorphism preserves V_1 = sl_2 and so acts on it by
    an element of SO(3) (which acts on L(k), of integral spin k/2), and the automorphisms trivial on V_1 act on the two
    sl_2-isotypic summands by scalars, 1 on L(0) and +-1 on L(k).  The involutions: (r, e) with r = 1 or the rotation by pi
    (one class in SO(3)) and e = +-1, not both trivial.  Below grade k + 1 (the first singular vector) L(0) is the universal
    affine algebra, whose twining character under r is prod 1/((1 - q^j) det(1 - r q^j | e, f)); L(k) contributes its top,
    the spin k/2 representation at grade k/4, on which r has trace (-1)^(k/2) (rotation) or k + 1 (identity).  Requires
    n <= k/4 + 1 (only the top of L(k)) and n <= k + 1."""
    if k % 4 or n > k // 4 + 1 or n > k + 1:
        raise ValueError("needs k = 0 mod 4 and n <= k/4 + 1")
    full = _euler((1, 1, 1), n)
    rot = _euler((1, -1, -1), n)
    out = []
    for name, tw, tr in (("rotation by pi", rot, (-1) ** (k // 2)), ("identity", full, k + 1)):
        for e in (1, -1):
            if name == "identity" and e == 1:
                continue
            ser = [(a + b) // 2 for a, b in zip(full, tw)]
            top = k // 4
            if top < n:
                ser[top] += (k + 1 + e * tr) // 2
            out.append({"class": f"({name}, {'+' if e > 0 else '-'})", "fixed_vacuum": ser, "rank": 1})
    return out


def dual_classes(target, n, fixed):
    """The classes of automorphisms g of order n of the VOA of the candidate `target` whose fixed-point vacuum character
    begins with `fixed` (integers; None where the enclosure did not decide).  The VOA is the one of the identification of
    the target: L_g(k) (a simple-current extension by no current; Aut = the adjoint group of g when g has no outer
    automorphism), compared by the dimension of the fixed-point subalgebra; or A_{1,k}^D, compared by the fixed-point
    characters (`a1_d_involutions`).  Returns {"automorphism group", "classes": [{"class", "matches", ...}]}."""
    from .. import identify
    from ..residue import blocks as rblocks
    spec = identify.identification(target)["spec"]
    if spec.get("kind") != "sce" or len(spec["blocks"]) != 1:
        raise NotImplementedError(f"automorphisms of the VOA of No. {target}")
    series, rank, k = rblocks.parse(spec["blocks"][0])
    if not spec["generators"]:
        if series not in ("G2", "F4", "E8"):
            raise NotImplementedError("a simple Lie algebra with outer automorphisms")
        rk = int(series[1])
        out = []
        for kac, dim in inner_classes(series, None, n):
            out.append({"class": f"Kac coordinates {kac}", "fixed_dim": dim, "rank": rk,
                        "matches": fixed[1] is not None and dim == fixed[1]})
        return {"group": f"{series} (inner)", "classes": out}
    if series == "A" and rank == 1 and spec["generators"] == [[[k]]] and n == 2:
        m = len([x for x in fixed if x is not None])
        if any(x is None for x in fixed[:m]):
            raise ValueError("the fixed-point character is not decided")
        out = []
        for c in a1_d_involutions(k, m):
            out.append({**c, "matches": c["fixed_vacuum"] == list(fixed[:m])})
        return {"group": "SO(3) x Z_2", "classes": out}
    raise NotImplementedError(f"automorphisms of {spec}")


# ---------------------------------------------------------------------------
# the inverse-orbifold argument
# ---------------------------------------------------------------------------

ORDER = {197: 3, 394: 3, 488: 2}      # the prime n of the paper's statement (Z_3, Z_3, Z_2)


def _algebra_parts(alg):
    """(simple factors as (series, rank, level), r = the number of u(1) factors, the rank of the algebra)."""
    from ..residue import blocks as rblocks
    simple, r = [], 0
    for f in alg:
        if f.startswith("u(1)"):
            r += int(f.split("^")[1]) if "^" in f else 1
        else:
            simple.append(rblocks.parse(f))
    rank = r + sum(rk if rk is not None else int(s[1]) for s, rk, _ in simple)
    return simple, r, rank


def sigma_cases(alg, n, n1):
    """
    The automorphisms sigma of order n for a VOA V with V_1 = `alg` (an admissible algebra, a list of factors), as a list
    of cases {"sigma", "w" (the type), "fixed" (dim (V^sigma)_1)}, one of which occurs for every such V; None when no case
    analysis is set up.  sigma = exp(2 pi i h(0)) with h in a Cartan subalgebra of V_1; its twisted modules are the Li flows
    Delta(a h) M, of conformal weights L_0 + a h(0) + a^2 K/2 with K = (h, h) (normalized form of V), so its type is
    w = n^2 K / 2 mod n.

      A_{2,k} alone, n = 3   h = varpi, a fundamental coweight: sigma generates the centre of SU(3) and fixes V_1; K = 2k/3,
                             w = 3k = 0.  sigma is not 1 on V when K/2 is not integral (else Delta(varpi) V would be an
                             invertible V-module of weight K/2 mod 1 other than V).
      u(1)^r, any n          h in the u(1)^r part: sigma commutes with V_1 and fixes it; the type is unknown, so every w.
      A_{1,1} + ... + u(1)^r, r >= 2, n = 3: let Lambda be the lattice of charges of the u(1)^r part on V and mu in its dual.
                             Delta(mu) V is an invertible V-module, hence V (the datum has no other invertible object), so
                             q(mu) = (mu, mu)/2 is an integer: q is an integral quadratic form on Lambda^* / 3 Lambda^* = F_3^r.
                             It does not take the value 1 on every non-zero vector (q(x + y) + q(x - y) = 2 q(x) + 2 q(y)),
                             so some mu not in 3 Lambda^* has q(mu) = 0 or 2 mod 3.  q = 0: h = mu/3 is of type 0 and fixes
                             V_1.  q = 2: h = (alpha + mu)/3, alpha a root of the A_{1,1} factor (K = 2/9 + (mu, mu)/9,
                             w = 1 + 2 = 0), of type 0 and fixing V_1 except the two root vectors of that factor.
    """
    simple, r, _ = _algebra_parts(alg)
    if n == 3 and r == 0 and len(simple) == 1 and simple[0][:2] == ("A", 2):
        k = simple[0][2]
        K = F(2 * k, 3)
        if (n * n * K / 2) % n != 0 or (K / 2).denominator == 1:
            return None
        return [{"sigma": "the centre of SU(3)", "w": 0, "fixed": n1}]
    if n == 3 and r >= 2 and ("A", 1, 1) in simple:
        return [{"sigma": "exp(2 pi i mu(0)/3), mu in the charge-dual lattice of the u(1) part, (mu, mu)/2 = 0 mod 3",
                 "w": 0, "fixed": n1},
                {"sigma": "exp(2 pi i (alpha + mu)(0)/3), alpha a root of A1,1, (mu, mu)/2 = 2 mod 3", "w": 0,
                 "fixed": n1 - 2}]
    if r >= 1:
        return [{"sigma": f"an element of order {n} of the torus of the u(1) part", "w": w, "fixed": n1} for w in range(n)]
    return None


def inverse_orbifold(index):
    """Nos. 197, 394, 488 (module docstring): every admissible algebra, every case of `sigma_cases`."""
    from .. import classify as package
    from .inputs import admissible_algebras, simple_current_count
    cand = data.candidate(index)
    n = ORDER.get(index)
    if n is None:
        return {"status": "open", "why": "no inverse orbifold is set up for this candidate"}
    d = data.datum(cand["atlas_id"])
    if simple_current_count(d) != 1:
        return {"status": "open", "why": "the datum has invertible objects other than the vacuum"}
    adm = admissible_algebras(index)
    if not adm["applies"] or adm["truncated"]:
        return {"status": "open", "why": "the admissible current algebras are not determined"}
    v_rows = principal.candidate_rows(cand, LEVELS)
    excluded = {int(i) for i in data._load("exclusions.json")["excluded"] if i.isdigit()}
    algs = [(a["algebra"], sigma_cases(a["algebra"], n, cand["n_1"])) for a in adm["algebras"]]
    out = {"argument": ARGUMENT["inverse"], "n": n, "anomalous": {}, "algebras": []}
    # anomalous types: every principal part of (U), (Z), (R), judged by (P), (T) on the rows of V
    for w in sorted({c["w"] for _, cases in algs if cases for c in cases if c["w"]}):
        rep, eqs = equations(cand["atlas_id"], cand["c"], n, w)
        _, pts, nodes = principal_parts(rep, eqs, v_rows, None)
        kc = certificates(cand["atlas_id"], cand["c"], n, w)[2] if pts else None
        out["anomalous"][w] = {"n_forms": eqs["n_forms"], "nodes": nodes,
                               "judged": [judge(rep, eqs, kc, p, v_rows, None) for p in pts]}
    # type 0: every target and relabelling
    rep, eqs, kc = certificates(cand["atlas_id"], cand["c"], n, 0)
    judged, per_target = [], []
    for T, rels in _targets(cand):
        for t_rows in rels:
            _, pts, nodes = principal_parts(rep, eqs, v_rows, t_rows)
            js = [judge(rep, eqs, kc, p, v_rows, t_rows) for p in pts]
            per_target.append({"target": T, "principal_parts": len(pts), "pass_P_T": sum(not j["excluded"] for j in js)})
            judged += [(T, j) for j in js if not j["excluded"]]
    out["type0"] = {"n_forms": eqs["n_forms"], "components": len(rep.comps), "rows": rep.R, "polar_rows": len(rep.polar),
                    "targets": per_target, "kappa_log10": [eqs["certificate"]["kappa_log10"], kc["kappa_log10"]]}
    target_info = {}

    def land(T, j, alg):
        """The number of VOAs V // sigma = VOA of T, g of the matching classes (rank of V^sigma_1 = rank of V_1)."""
        if T in excluded:
            return 0, f"No. {T} is excluded"
        if T == index:
            return None, "V // sigma lands on the candidate itself"
        if T not in target_info:
            target_info[T] = package.classify(T)
        tc = target_info[T]
        if tc["status"] != "classified":
            return None, f"No. {T} is not classified"
        dc = dual_classes(T, n, j["fixed_vacuum"])
        ok = [c["class"] for c in dc["classes"] if c["matches"] and c["rank"] == _algebra_parts(alg)[2]]
        return tc["n_voas"] * len(ok), f"No. {T} ({tc['n_voas']} VOA, method {tc['method']}); g in {ok or 'no class'} of {dc['group']}"

    lands = []
    for alg, cases in algs:
        rec = {"algebra": " + ".join(alg), "cases": []}
        if cases is None:
            rec.update(n_voas=None, why="no case analysis for sigma")
            out["algebras"].append(rec)
            continue
        total = 0
        for c in cases:
            if c["w"]:
                surv = [j for j in out["anomalous"][c["w"]]["judged"] if not j["excluded"] and fixed_dimension_is(j, c["fixed"])]
                cnt = 0 if not surv else None
                rec["cases"].append({**c, "survivors": len(surv), "n_voas": cnt})
            else:
                cnt, notes = 0, []
                for T, j in judged:
                    if not fixed_dimension_is(j, c["fixed"]):
                        continue
                    k, why = land(T, j, alg)
                    notes.append({"target": T, "principal_part": j["principal_part"], "fixed_vacuum": j["fixed_vacuum"],
                                  "n_voas": k, "why": why})
                    if k:
                        lands.append(T)
                    cnt = None if (cnt is None or k is None) else cnt + k
                rec["cases"].append({**c, "lands": notes, "n_voas": cnt})
            total = None if (total is None or cnt is None) else total + cnt
        rec["n_voas"] = total
        out["algebras"].append(rec)
    counts = [a["n_voas"] for a in out["algebras"]]
    out["lands"] = sorted(set(lands))
    if any(c is None for c in counts):
        out.update(status="open", n_voas=None,
                   why="; ".join(a["algebra"] + ": not decided" for a in out["algebras"] if a["n_voas"] is None))
    elif sum(counts) == 0:
        out.update(status="open", n_voas=0, why="no VOA found, but the candidate is identified")
    else:
        out.update(status="classified", n_voas=sum(counts),
                   why=f"V // sigma on No. {', '.join(str(t) for t in out['lands'])}; the other admissible algebras carry no VOA"
                   if len(algs) > 1 else f"V // sigma on No. {', '.join(str(t) for t in out['lands'])}")
    return out


def classify(index, identified=True):
    """The orbifold arguments for candidate `index`: {"status": "classified" | "open", "n_voas", "argument", "why", ...}."""
    t0 = time.time()
    try:
        if index in (142, 143, 164):
            res = twisted_double(index)
        elif index in ORDER:
            res = inverse_orbifold(index)
        else:
            res = {"status": "open", "why": "no orbifold argument for this candidate"}
    except (NotImplementedError, ArithmeticError, ValueError) as exc:
        res = {"status": "open", "why": f"{type(exc).__name__}: {exc}"}
    res["seconds"] = round(time.time() - t0, 2)
    return res
