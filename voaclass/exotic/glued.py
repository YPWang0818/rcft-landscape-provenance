"""
The constructions U = <h, Y> inside the lattice vertex operator algebra V_Lambda of a glued lattice Lambda = X_7 + Z g of rank 8
(Part III, Nos. 163 and 399; No. 400 is an orbifold of No. 399), exactly over the imaginary quadratic field K = Q(sqrt D).

Data (data/exotic/<candidate>/construction.json): the Gram matrix of Lambda (the root lattice X_7 with simple roots alpha_1..alpha_7
and g with (g, alpha_i) = delta_{i7}, (g, g) = 4), the torus of h (vectors c: the weight of e^beta is ((c, beta))_c), a basis of
h = U_1, the space Y of affine primaries of weight two (as found, and an LLL-reduced integral basis with the highest-weight vectors),
the data of the compact involution and the Virasoro vectors.  Vectors are exact.KVec (keys of lvoa, coordinates a + b sqrt D).

    C = Construction(candidate)
    C.u1(), C.u2()                    U_1 = h, U_2 = L(h)_2 + Y as {h-weight block: [KVec]} (exact K-bases)
    C.unitarity()                     phi' = r phi_Lambda preserves U_1 and U_2 exactly (record)
    C.virasoro()                      the Hermitian Virasoro vectors e = rho^(1/2) e' and the decomposition of omega (record)

Exact linear algebra over K is done in Q^(2n) through K -> M_2(Q) (python-flint fmpq_mat): a K-vector v gives the two rational
rows v and sqrt(D) v; the rank over K is half the rank over Q.
"""
import functools
import json
import math
import os
from fractions import Fraction as F

import flint

from . import stage
from .exact import Algebra, KVec, parse_key
from .field import Field

DATA = os.path.join(stage.ROOT, "data", "exotic")


def _fq(x):
    x = F(x)
    return flint.fmpq(x.numerator, x.denominator)


def _ff(q):
    return F(int(q.p), int(q.q))


# ------------------------------------------------------------------------------------------------ linear algebra over K
class KLin:
    """Exact linear algebra over K = Q(sqrt D) on K-vectors (KVec) of a lattice VOA."""

    def __init__(self, field):
        if field.k != 1:
            raise ValueError("a quadratic field is needed")
        self.K, self.D = field, field.D[0]

    def rows(self, vectors, keys):
        """The rational 2m x 2n matrix of the K-span of the vectors over the keys (each vector gives v and sqrt(D) v)."""
        col = {k: i for i, k in enumerate(keys)}
        n = len(keys)
        M = flint.fmpq_mat(2 * len(vectors), 2 * n)
        for t, v in enumerate(vectors):
            for k, (a, b) in v.co.items():
                j = col[k]
                M[2 * t, 2 * j] = flint.fmpq(a, v.den)
                M[2 * t, 2 * j + 1] = flint.fmpq(b, v.den)
                M[2 * t + 1, 2 * j] = flint.fmpq(self.D * b, v.den)
                M[2 * t + 1, 2 * j + 1] = flint.fmpq(a, v.den)
        return M

    @staticmethod
    def keys_of(*groups):
        return sorted({k for g in groups for v in g for k in v.co})

    def rank(self, vectors):
        if not vectors:
            return 0
        keys = self.keys_of(vectors)
        r = self.rows(vectors, keys).rank()
        if r % 2:
            raise ArithmeticError("odd rational rank: not a K-span")
        return r // 2

    def contains(self, basis, vectors):
        """Do the K-vectors `vectors` lie in the K-span of `basis`?"""
        if not vectors:
            return True
        if not basis:
            return all(v.iszero() for v in vectors)
        keys = self.keys_of(basis, vectors)
        r0 = self.rows(basis, keys).rank()
        return self.rows(list(basis) + list(vectors), keys).rank() == r0

    def basis(self, vectors):
        """A K-basis (reduced row echelon form over K) of the span: a list of KVec."""
        vectors = [v for v in vectors if not v.iszero()]
        if not vectors:
            return []
        keys = self.keys_of(vectors)
        R, rk = self.rows(vectors, keys).rref()
        out, n = [], len(keys)
        for i in range(rk):
            j = next(c for c in range(2 * n) if R[i, c] != 0)
            if j % 2:
                continue
            co = {}
            for c in range(n):
                a, b = _ff(R[i, 2 * c]), _ff(R[i, 2 * c + 1])
                if a or b:
                    co[keys[c]] = (a, b)
            out.append(KVec.from_fractions(self.K, co))
        if 2 * len(out) != rk:
            raise ArithmeticError("the rational row space is not a K-subspace")
        return out

    def kernel_rows(self, M, ncols_k):
        """A K-basis of {c in K^ncols_k : M c = 0} for a rational matrix M acting on Q^(2 ncols_k) as the K-linear map in the
        2x2 embedding (columns interleaved as above).  Returned as lists of (a, b) pairs."""
        R, rk = M.rref()
        piv = []
        for i in range(rk):
            piv.append(next(c for c in range(M.ncols()) if R[i, c] != 0))
        free = [c for c in range(M.ncols()) if c not in piv]
        vecs = []
        for f_ in free:
            v = [F(0)] * M.ncols()
            v[f_] = F(1)
            for i, pc in enumerate(piv):
                v[pc] = -_ff(R[i, f_])
            vecs.append(v)
        out = []
        for v in vecs:
            out.append([(v[2 * c], v[2 * c + 1]) for c in range(ncols_k)])
        return out


def kmul(a, b, D):
    return (a[0] * b[0] + D * a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def kinv(a, D):
    n = a[0] * a[0] - D * a[1] * a[1]
    return (a[0] / n, -a[1] / n)


# ------------------------------------------------------------------------------------------------ characters on lattices
def character_consistent(gens, vals):
    """Is there a homomorphism chi from the lattice generated by the integer (or rational) vectors `gens` to (Q_{>0}, *) with
    chi(gens[i]) = vals[i]?  Integer row reduction (Euclid on the pivots) carrying the values; the remaining zero rows must have
    the value 1.  Returns (ok, rank)."""
    if not gens:
        return True, 0
    den = 1
    for g in gens:
        for x in g:
            den = math.lcm(den, F(x).denominator)
    work = [([int(F(x) * den) for x in g], F(v)) for g, v in zip(gens, vals)]
    if any(v <= 0 for _, v in work):
        return False, 0
    n = len(work[0][0])
    basis = []
    for col in range(n):
        while True:
            nz = sorted((abs(r[col]), t) for t, (r, _) in enumerate(work) if r[col])
            if len(nz) <= 1:
                break
            t0 = nz[0][1]
            r0, v0 = work[t0]
            for _, t in nz[1:]:
                r, v = work[t]
                q = r[col] // r0[col]
                if q:
                    work[t] = ([x - q * y for x, y in zip(r, r0)], v / v0 ** q)
        nz = [t for t, (r, _) in enumerate(work) if r[col]]
        if nz:
            basis.append(work.pop(nz[0]))
    return all(v == 1 for _, v in work), len(basis)


# ------------------------------------------------------------------------------------------------ the construction
class Construction:
    def __init__(self, candidate, lmax=3):
        path = os.path.join(DATA, str(candidate), "construction.json")
        with open(path) as f:
            self.data = d = json.load(f)
        self.candidate = candidate
        self.K = Field(*d["field"])
        self.D = d["field"][0]
        self.kl = KLin(self.K)
        self.G = [[int(x) for x in row] for row in d["lattice"]["gram"]]
        self.r = len(self.G)
        self.forms = [[F(x) for x in c] for c in d["torus"]["forms"]]
        self.A = Algebra(self.G, self.K, lmax=lmax)
        self._vec = lambda js: KVec.from_json(self.K, js)

    # --- the lattice
    def ip(self, a, b):
        return sum(F(a[i]) * self.G[i][j] * F(b[j]) for i in range(self.r) for j in range(self.r))

    def hweight(self, key):
        beta = key[0]
        return tuple(self.ip(c, beta) for c in self.forms)

    def split(self, v):
        """The components of a K-vector in the h-weight blocks: {weight: KVec}."""
        parts = {}
        for k, co in v.co.items():
            parts.setdefault(self.hweight(k), {})[k] = co
        return {w: KVec(self.K, co, v.den) for w, co in parts.items()}

    def blocks(self, vectors):
        """{h-weight: K-basis of the span of the weight components}."""
        acc = {}
        for v in vectors:
            for w, c in self.split(v).items():
                acc.setdefault(w, []).append(c)
        return {w: self.kl.basis(vs) for w, vs in acc.items()}

    # --- the spaces
    @functools.lru_cache(maxsize=None)
    def h(self):
        return [self._vec(v) for v in self.data["h"]]

    @functools.lru_cache(maxsize=None)
    def Y(self):
        return [self._vec(v) for v in self.data["Y"]]

    @functools.lru_cache(maxsize=None)
    def Y_reduced(self):
        return [self._vec(v) for v in self.data["Y_reduced"]]

    @functools.lru_cache(maxsize=None)
    def Y_hw(self):
        return [(tuple(F(x) for x in e["weight"]), self._vec(e["vector"])) for e in self.data["Y_highest_weight"]]

    def vacuum(self):
        return KVec(self.K, {((0,) * self.r, ()): (1, 0)})

    @functools.lru_cache(maxsize=None)
    def affine2(self):
        """L(h)_2: the x_(-1) y and x_(-2) 1 for x, y in the basis of h, as h-weight blocks."""
        h = self.h()
        vac = self.vacuum()
        vecs = [self.A.prod(x, -2, vac) for x in h]
        for i, x in enumerate(h):
            for y in h[i:]:
                vecs.append(self.A.prod(x, -1, y))
        return self.blocks(vecs)

    @functools.lru_cache(maxsize=None)
    def u1(self):
        return self.blocks(self.h())

    @functools.lru_cache(maxsize=None)
    def u2(self):
        acc = {w: list(b) for w, b in self.affine2().items()}
        for w, b in self.blocks(self.Y()).items():
            acc.setdefault(w, []).extend(b)
        return {w: self.kl.basis(vs) for w, vs in acc.items()}

    def dim(self, blocks):
        return sum(len(b) for b in blocks.values())

    def in_u2(self, v):
        U2 = self.u2()
        return all(self.kl.contains(U2.get(w, []), [c]) for w, c in self.split(v).items())

    # --- the data checks: Y as found and the reduced basis span the same space; the highest-weight vectors lie in Y
    def check_y(self):
        Yb = self.blocks(self.Y())
        Rb = self.blocks(self.Y_reduced())
        same = set(Yb) == set(Rb) and all(len(Yb[w]) == len(Rb[w]) and self.kl.contains(Yb[w], Rb[w]) for w in Yb)
        hw_in = all(self.kl.contains(Yb.get(wt, []), [v]) for _, v in self.Y_hw() for wt in self.split(v))
        aff = self.affine2()
        aff_dim = self.dim(aff)
        u2 = self.u2()
        return {"dim_Y": self.dim(Yb), "reduced_basis_spans_Y": same, "highest_weight_vectors_in_Y": hw_in,
                "highest_weight_vectors": len(self.Y_hw()), "dim_affine_part": aff_dim, "dim_U2": self.dim(u2),
                "dim_U1": self.dim(self.u1()), "U2_blocks": len(u2)}

    # --- the compact involution
    def lam(self):
        """The signs lambda_i: (e^-alpha_i)_(2 h_i - 1) e^alpha_i = lambda_i (-1)^h_i 1 with (alpha_i, alpha_i) = 2 h_i, so that
        theta(e^beta) = prod_{i: beta_i odd, lambda_i < 0} (-1) e^-beta is the lift of -1 whose form is positive."""
        out = []
        for i in range(self.r):
            b = tuple(int(j == i) for j in range(self.r))
            hh = self.G[i][i] // 2
            x = KVec(self.K, {(tuple(-t for t in b), ()): (1, 0)})
            y = KVec(self.K, {(b, ()): (1, 0)})
            val = self.A.vacuum(self.A.prod(x, 2 * hh - 1, y))[0]
            out.append(1 if val * (-1) ** hh > 0 else -1)
        return out

    def phi_std(self, v, lam):
        """phi_Lambda: c alpha(-n)... e^beta -> conj(c) (-1)^#osc theta-sign(beta) alpha(-n)... e^-beta (antilinear)."""
        co = {}
        for (beta, osc), (a, b) in v.co.items():
            s = (-1) ** len(osc)
            for i, x in enumerate(beta):
                if x % 2 and lam[i] < 0:
                    s = -s
            co[(tuple(-x for x in beta), osc)] = (s * a, -s * b)
        return KVec(self.K, co, v.den)

    def rho_function(self):
        u = self.data["unitarity"]
        torus = [[F(x) for x in t] for t in u["torus"]]
        gens = [[F(x) for x in c["difference"]] for c in u["rho"]]
        vals = [F(c["value"]) for c in u["rho"]]
        nt, ng = len(torus), len(gens)
        Dm = flint.fmpq_mat(nt, ng, [_fq(gens[j][t]) for t in range(nt) for j in range(ng)])
        if Dm.rank() != ng:
            raise ArithmeticError("the generating differences are not independent")
        AtA = Dm.transpose() * Dm
        AtAi = AtA.inv()
        cache = {}

        def tw(key):
            return tuple(self.ip(t, key[0]) for t in torus)

        def rho(d):
            d = tuple(F(x) for x in d)
            if d not in cache:
                if not any(d):
                    cache[d] = F(1)
                else:
                    rhs = flint.fmpq_mat(nt, 1, [_fq(x) for x in d])
                    n_ = AtAi * (Dm.transpose() * rhs)
                    if Dm * n_ != rhs or any(int(n_[j, 0].q) != 1 for j in range(ng)):
                        raise ArithmeticError(f"the difference {d} is not in the lattice on which rho is given")
                    val = F(1)
                    for j in range(ng):
                        val *= vals[j] ** int(n_[j, 0].p)
                    cache[d] = val
            return cache[d]
        return tw, rho, gens, vals

    def twisted(self, v, lam, tw, rho):
        """r phi_Lambda(v) up to one positive scalar: the coefficient at a key k of phi(v) times rho(tw(k) - tw(k0))."""
        w = self.phi_std(v, lam)
        if w.iszero():
            return w
        k0 = min(w.co)
        t0 = tw(k0)
        co = {}
        for k, (a, b) in w.co.items():
            c = rho(tuple(x - y for x, y in zip(tw(k), t0)))
            co[k] = (a * c, b * c)
        return KVec.from_fractions(self.K, {k: (F(a, w.den), F(b, w.den)) for k, (a, b) in co.items()})

    def v1_form_positive(self, lam):
        """The Hermitian form H(x, y) = -(phi x)_(1) y on V_1 is diagonal in the basis of states and positive."""
        out = True
        keys = self.A.keys(1)
        for k in keys:
            x = KVec(self.K, {k: (1, 0)})
            val = self.A.vacuum(self.A.prod(self.phi_std(x, lam), 1, x))
            if val[1] != 0 or -val[0] <= 0:
                out = False
        return out, len(keys)

    def unitarity(self):
        lam = self.lam()
        tw, rho, gens, vals = self.rho_function()
        stable = {}
        for n, blocks in ((1, self.u1()), (2, self.u2())):
            ok, cnt = True, 0
            for w, B in blocks.items():
                wneg = tuple(-x for x in w)
                target = blocks.get(wneg, [])
                imgs = [self.twisted(b, lam, tw, rho) for b in B]
                cnt += len(imgs)
                if not self.kl.contains(target, imgs):
                    ok = False
            stable[n] = {"vectors": cnt, "stable": ok}
        pos, nv1 = self.v1_form_positive(lam)
        return {"lambda": lam, "rho": {"generators": [[str(x) for x in g] for g in gens], "values": [str(v) for v in vals],
                                       "positive": all(v > 0 for v in vals)},
                "U1": stable[1], "U2": stable[2], "V1_form_positive": pos, "V1_states": nv1}

    # --- Virasoro vectors
    def omega(self):
        return self.A.conformal()

    def virasoro(self):
        """The two Hermitian Virasoro vectors: e' in U_2, the Virasoro relations exactly, phi'(e') = varrho e' for a positive
        character varrho of the torus of h, the frame of h-invariants and the averages; the decomposition of omega."""
        vd = self.data["virasoro"]
        A, K = self.A, self.K
        lam = self.lam()
        tw, rho, rgens, rvals = self.rho_function()
        om = self.omega()
        frame = [self._vec(f) for f in vd["frame"]]
        labels = vd["frame_labels"]
        nf = len(frame)
        # the frame: h-invariant (x_(0) f = 0, x in h), in U_2, omega = combination given
        inv = all(A.prod(x, 0, f).iszero() for x in self.h() for f in frame)
        in_u2 = all(self.in_u2(f) for f in frame)
        omf = [F(x) for x in vd["omega_in_frame"]]
        comb = None
        for c, f in zip(omf, frame):
            if c:
                t = f.scale(c)
                comb = t if comb is None else comb + t
        omega_ok = (comb - om).iszero()
        # the invariant space of U_2: the kernel of the x_(0), x in h, on the block of h-weight 0
        U20 = self.u2()[tuple(F(0) for _ in self.forms)]
        imgs = [[A.prod(x, 0, b) for b in U20] for x in self.h()]
        keys = KLin.keys_of(*imgs) if any(not v.iszero() for row in imgs for v in row) else []
        n0 = len(U20)
        if keys:
            col = {k: i for i, k in enumerate(keys)}
            M = flint.fmpq_mat(2 * len(keys) * len(imgs), 2 * n0)
            for xi, row in enumerate(imgs):
                for j, v in enumerate(row):
                    for k, (a, b) in v.co.items():
                        i = xi * len(keys) + col[k]
                        # coefficient c_j = p + q s contributes (p + q s)(a + b s)/den
                        M[2 * i, 2 * j] += flint.fmpq(a, v.den)
                        M[2 * i, 2 * j + 1] += flint.fmpq(self.D * b, v.den)
                        M[2 * i + 1, 2 * j] += flint.fmpq(b, v.den)
                        M[2 * i + 1, 2 * j + 1] += flint.fmpq(a, v.den)
            dim_inv = 2 * n0 - M.rank()
            dim_inv //= 2
        else:
            dim_inv = n0
        frame_rank = self.kl.rank(frame)
        # Gram matrix of the frame: (a, b) = a_(3) b (quasi-primary vectors of weight two)
        def form(a, b):
            return A.vacuum(A.prod(a, 3, b))
        Gf = [[form(a, b) for b in frame] for a in frame]
        rational = all(g[1] == 0 for row in Gf for g in row)
        Gq = flint.fmpq_mat(nf, nf, [_fq(g[0]) for row in Gf for g in row])
        Gqi = Gq.inv()
        quasi = all(A.prod(om, 2, f).iszero() for f in frame)
        out = {"frame_labels": labels, "frame_h_invariant": inv, "frame_in_U2": in_u2, "frame_quasi_primary": quasi,
               "omega_in_frame": [str(x) for x in omf], "omega_is_the_frame_combination": omega_ok,
               "dim_invariants_U2": dim_inv, "frame_rank": frame_rank, "frame_form_rational": rational, "vectors": []}
        # the conformal vectors of the factors of h: Virasoro of the stated central charge, acting as 1 on their currents
        cvecs = {}
        for name, f in zip(labels, frame):
            if name in vd["decomposition"]["conformal_vectors_of_h"]:
                c2 = form(f, f)[0]
                vir = A.prod(f, 1, f) == f.scale(2) and A.prod(f, 2, f).iszero() and A.prod(f, 0, f) == A.prod(om, 0, f)
                cvecs[name] = {"c": str(2 * c2), "virasoro": vir}
        out["conformal_vectors_of_h"] = cvecs
        avgs = []
        for ent in vd["vectors"]:
            e = self._vec(ent["vector"])
            e1 = A.prod(e, 1, e)
            rel = {"e(0)e = L_-1 e": A.prod(e, 0, e) == A.prod(om, 0, e), "e(1)e = 2e": e1 == e.scale(2),
                   "e(2)e = 0": A.prod(e, 2, e).iszero(), "L_1 e = 0": A.prod(om, 2, e).iszero()}
            c = form(e, e)
            cc = (2 * c[0], 2 * c[1])
            # phi'(e') = varrho e': the ratios q_k = phi(e')_k / e'_k with the generators (0, d) of rho^-1 define a positive
            # character on the lattice of pairs (h-weight, T_c-weight)
            ph = self.phi_std(e, lam)
            same_support = set(ph.co) == set(e.co)
            gens, vals = [], []
            ok_vals = same_support
            for k, co in e.co.items():
                q = kmul((F(ph.co[k][0], ph.den), F(ph.co[k][1], ph.den)), kinv((F(co[0], e.den), F(co[1], e.den)), self.D), self.D) \
                    if k in ph.co else (F(0), F(0))
                if q[1] != 0 or q[0] <= 0:
                    ok_vals = False
                    continue
                gens.append(list(self.hweight(k)) + list(tw(k)))
                vals.append(q[0])
            for g, v in zip(rgens, rvals):
                gens.append([F(0)] * len(self.forms) + list(g))
                vals.append(1 / v)
            consistent, rank = character_consistent(gens, vals) if ok_vals else (False, 0)
            # the average: the orthogonal projection onto the frame (= the invariants, when they have the frame's dimension)
            pr = [form(f, e) for f in frame]
            if any(x[1] for x in pr):
                avg = None
            else:
                rhs = flint.fmpq_mat(nf, 1, [_fq(x[0]) for x in pr])
                sol = Gqi * rhs
                avg = [_ff(sol[i, 0]) for i in range(nf)]
            avgs.append(avg)
            out["vectors"].append({"m": ent["m"], "c": str(cc[0]) if cc[1] == 0 else None, "c_expected": ent["c"],
                                   "in_U2": self.in_u2(e), "relations": rel, "hermitian_twist_positive_character": consistent,
                                   "pair_lattice_rank": rank, "average": [str(x) for x in avg] if avg else None,
                                   "average_expected": ent["average_in_frame"]})
        dec = vd["decomposition"]
        t = [F(x) for x in dec["t"]]
        a = {k: F(v) for k, v in dec["conformal_vectors_of_h"].items()}
        tot = [F(0)] * nf
        for ti, av in zip(t, avgs):
            for i in range(nf):
                tot[i] += ti * (av[i] if av else F(0))
        for i, name in enumerate(labels):
            tot[i] += a.get(name, F(0))
        out["decomposition"] = {"t": [str(x) for x in t], "conformal_vectors_of_h": {k: str(v) for k, v in a.items()},
                                "sum_in_frame": [str(x) for x in tot], "equals_omega": tot == omf}
        return out


# ------------------------------------------------------------------------------------------------ lattices
def vertex_dims(G, N, shift=None):
    """(top, [dim (V_{L+shift})_{top+n} for n <= N]): the theta series (voaclass.lattices.theta, exact) times the partitions of
    rank(L) colours."""
    from ..lattices.theta import theta_series
    r = len(G)
    h, th = theta_series(G, shift, N + 1)
    p = [1] + [0] * N
    for _ in range(r):
        for k in range(1, N + 1):
            for n in range(k, N + 1):
                p[n] += p[n - k]
    return h, [sum(th[i] * p[n - i] for i in range(n + 1)) for n in range(N + 1)]


def gram_det(G):
    return int(flint.fmpz_mat([[int(x) for x in row] for row in G]).det())


def discriminant_group(G):
    """(order, cyclic generator or None, its norm modulo 2): the dual lattice modulo L through the rows of G^-1."""
    r = len(G)
    Gi = flint.fmpq_mat(r, r, [int(x) for row in G for x in row]).inv()
    det = abs(gram_det(G))
    rows = [[_ff(Gi[i, j]) for j in range(r)] for i in range(r)]
    best = None
    for i in range(r):
        o = 1
        for x in rows[i]:
            o = math.lcm(o, x.denominator)
        if o == det:
            v = rows[i]
            best = v
            break
    if best is None:
        return det, None, None
    nrm = sum(best[i] * G[i][j] * best[j] for i in range(r) for j in range(r))
    return det, best, nrm


def genus(G, prec=256):
    """The genus of the even lattice with Gram matrix G (rank 8, odd determinant; Section "The ambient lattice": the form alone
    leaves one lattice), with the lattice code of the classification (voaclass.lattices): the values of the discriminant
    form and the number of forms with these values (one: the form, hence the genus, is determined by them); the classes found
    by Kneser neighbours at the least prime not dividing det (genus.genus_classes); |O(L)| of each (autgroup.order); the mass
    of the genus (autgroup.mass, Minkowski-Siegel, ball arithmetic) and whether it contains sum 1/|O(L)| exactly; complete
    when the gap is below Minkowski's 1/|largest finite subgroup of GL_8(Z)| (autgroup.genus_is_complete)."""
    from flint import ctx
    from ..lattices import autgroup as ag, genus as gn
    G = [[int(x) for x in row] for row in G]
    det = gn._det(G)
    vals = gn.discriminant_values(G)
    forms = gn.forms_with_values(det, vals)
    p = next(q for q in range(2, 100) if det % q and all(q % r for r in range(2, q)))
    classes = gn.genus_classes(G, p)
    orders = [ag.order(L) for L in classes]
    total = sum(F(1, o) for o in orders)
    m = ag.mass(G, prec)
    old, ctx.prec = ctx.prec, prec
    try:
        contains = bool((m * total.denominator - total.numerator).contains(0))      # the rational sum 1/|O| lies in the ball
    finally:
        ctx.prec = old
    return {"rank": len(G), "det": det, "values": [str(v) for v in vals], "forms_with_these_values": len(forms),
            "neighbour_prime": p, "classes": len(classes), "orders": orders, "sum_inverse_orders": str(total),
            "mass": str(m), "mass_contains_sum": contains, "complete": bool(ag.genus_is_complete(classes, prec))}


def check_genus(rec, order):
    """One class, of the given |O(L)|, with mass = 1/|O(L)|, and the discriminant form determined by its values."""
    return (rec["forms_with_these_values"] == 1 and rec["classes"] == 1 and rec["orders"] == [order]
            and rec["sum_inverse_orders"] == str(F(1, order)) and rec["mass_contains_sum"] and rec["complete"])


def coset_minimum(G, shift):
    """Half the minimal norm of L + shift (the lowest weight of V_{L+shift})."""
    from ..lattices.theta import theta_series
    return theta_series(G, shift, 1)[0]


def positive_definite(G, lam):
    """Is G - lam I positive definite?  (leading principal minors, exactly)"""
    r = len(G)
    M = [[F(G[i][j]) - (lam if i == j else 0) for j in range(r)] for i in range(r)]
    for k in range(1, r + 1):
        if flint.fmpq_mat(k, k, [_fq(M[i][j]) for i in range(k) for j in range(k)]).det() <= 0:
            return False
    return True


# ------------------------------------------------------------------------------------------------ the moment certificate
def moment_certificate(G, known, upper, lower, hmin, sigma2, psi, N=60, prec=400):
    """Proposition "moment certificate" for U in V_L (L = the lattice of Gram matrix G, c = rank L), through
    voaclass.exotic.moment.certificate with its `gram` option (the tail n > N bounded through theta_L)."""
    from . import moment
    _, V = vertex_dims(G, N)
    res = moment.certificate(V, known, len(G), hmin, sigma2, psi, upper=upper, lower=lower, N=N, prec=prec, gram=G)
    return {"lambda_min_lower_bound": str(moment._lambda_min_lower(G)), "dim_V": V[:6], "ends": res}


# ------------------------------------------------------------------------------------------------ modular data
def datum_search(D2_target, prec=256):
    """The unitary modular data of rank <= 12 (data/modular_data_rank12.json, all 614) whose global dimension sum d_i^2 overlaps
    the ball D2_target (a function returning an arb at the working precision): (number of data, hits)."""
    from flint import ctx
    from .. import data
    old = ctx.prec
    ctx.prec = prec
    try:
        target = D2_target()
        hits = []
        for d, D2 in data.global_dimension_hits(target, 128):
            dims = data.quantum_dimensions(d, 128)
            hits.append({"atlas_id": d.get("atlas_id"), "rank": d["rank"], "c": d.get("c"), "spins": d["spins"],
                         "dimensions": [x.str(8) for x in dims], "key": d.get("key") or d.get("id") or d.get("nrw_label"),
                         "datum": {k: v for k, v in d.items() if k not in ("fusion", "dimensions")}})
        return len(data.all_data_rank12()), hits
    finally:
        ctx.prec = old


def lowest_weight_bounds(atlas_id, overrides=None):
    """The smallest positive representative of each spin (0 for the unit object), with overrides {object: bound}."""
    from .. import data
    d = data.datum(atlas_id)
    h = []
    for i, s in enumerate(d["spins"]):
        x = F(s)
        if i:
            while x <= 0:
                x += 1
        h.append(x)
    for i, v in (overrides or {}).items():
        h[i] = F(v)
    return h


def polar_plane(atlas_id, c, h, prec=640, n_out=8):
    """The weight-0 vector-valued modular functions for the datum with exponents h_i - c/24, numerically (C solver: a truncated
    Hejhal system at high precision, null space by the eigenvalue gap, rationals recognized; no enclosure -- the certified version
    is voaclass.vvmf.certify): {"dim", "basis": rows per object (Fractions, n_out coefficients)}."""
    from .. import data
    from ..vvmf import api, engine as ve
    d = data.datum(atlas_id)
    row_of, reps = api.reduced_rows(d)
    exps = [x - F(c) / 24 for x in h]
    S = data.modular_S(d, prec)
    sp = ve.solution_space(S, exps, row_of, n_terms=n_out + 14, n_out=n_out, prec=prec)
    basis = [[[x for x in b[row_of[i]]] for i in range(d["rank"])] for b in sp["basis"]]
    return {"dim": sp["dim"], "basis": basis, "rank": d["rank"]}


def express(rows, target):
    """Coefficients x with sum x_i rows[i] = target (lists of Fractions of equal length), exactly, or None."""
    n = len(rows)
    if n == 0:
        return None if any(target) else []
    m = len(target)
    A = flint.fmpq_mat(m, n, [_fq(rows[j][i]) for i in range(m) for j in range(n)])
    b = flint.fmpq_mat(m, 1, [_fq(x) for x in target])
    Ab = flint.fmpq_mat(m, n + 1, [(_fq(rows[j][i]) if j < n else _fq(target[i])) for i in range(m) for j in range(n + 1)])
    if Ab.rank() != A.rank():
        return None
    R, rk = Ab.rref()
    x = [F(0)] * n
    for i in range(rk):
        j = next(c for c in range(n + 1) if R[i, c] != 0)
        if j == n:
            return None
        x[j] = _ff(R[i, n])
    chk = [sum(x[j] * rows[j][i] for j in range(n)) for i in range(m)]
    return x if chk == list(target) else None


def hperp_rows(C, S, p, r):
    """h-perp in V_1 by the h-weight blocks of the sector S, modulo the ideal r over p: the kernel of the pairing
    (u, v) = -u_(1) v with the basis of h in the opposite block.  Returns ({block: rows}, full_rank); when every pairing matrix has
    full rank modulo p the kernels are the reductions of the exact h-perp."""
    import numpy as np
    from . import modp
    V1, full_rank = {}, True
    hblocks = C.u1()
    for b in S.weights(1):
        n = S.size(1, b)
        if n == 0:
            continue
        keys = S.keys(1, b)
        neg = tuple(-F(x) for x in b)
        rows = []
        for u in hblocks.get(neg, []):
            rows.append([C.K.reduce(C.A.vacuum(C.A.prod(u, 1, KVec(C.K, {S.algebra_key(k): (1, 0)}))), r, p) for k in keys])
        if rows:
            sp = modp.Span(p, n, base=np.array(rows, dtype=np.uint64))
            full_rank &= sp.rank() == len(rows)
            ker = sp.kernel().T
        else:
            ker = np.eye(n, dtype=np.uint64)
        if ker.shape[0]:
            V1[b] = np.ascontiguousarray(ker, dtype=np.uint64)
    return V1, full_rank


def run_certificate(C, params, p0, r0):
    """Proposition "strong generation, exactly" for C (letters: the basis of h, weight 1, and the reduced integral basis of Y, weight
    2; torus grading by the forms of h), with certificate.Engine:
      - at every ideal of params["primes"] (params["ideals"] of each): rank W_w and the closure of the non-raising letters;
      - with params["complement"] = top, at the ideal sqrt D -> r0 over p0: rank R_w (raising words on h-perp; the one extra vector x0
        of R_2 is the light stage extra_source), dim V_w and rank D'_w for w <= top.
    The a priori bound B is a stage of its own (run_bound)."""
    import numpy as np
    from .certificate import Engine
    letters = [({k: tuple(int(x) for x in co) for k, co in v.co.items()}, g)
               for v, g in [(x, 1) for x in C.h()] + [(y, 2) for y in C.Y_reduced()]]
    E = Engine(C.G, C.K, letters, params["wmax"], forms=C.forms)
    U = stage.units()                                  # full mode: work units p<p> (the ideals above p), p0_complement, bound
    ideals = []
    for p in params["primes"]:
        ideals += U(f"p{p}", lambda p=p: [
            {"p": rec["p"], "sqrtD": rec["ideal"][0], "rank_W": rec["rank_W"], "nonzero_images": rec["closure"]["checked"],
             "failures": len(rec["closure"]["failures"])} for rec in E.ideal_run(p, C.K.ideals(p)[:params.get("ideals", 2)])])
    out = {"source": "computed", "wmax": params["wmax"], "primes": params["primes"], "ideals": ideals,
           "log10_product": sum(math.log10(p) for p in params["primes"])}
    top = params.get("complement")
    if top:
        def complement():
            r = (r0,)
            S = E.sector(p0)
            V1, full = hperp_rows(C, S, p0, r)
            W = E.raising_spans(p0, [r], [{(0, E.zero): np.ones((1, 1), dtype=np.uint64)}], top)[0]
            om = C.omega()
            comp = E.complement_ranks(p0, r, V1, top=top, W=W, extra=[(dict(om.co), 2)])      # R_w of h-perp alone (x0: extra_source)
            return {"p": p0, "sqrtD": r0, "rank_W": comp["rank_W"], "rank_R_without_lowered": [comp["rank_R"][n] for n in range(1, top + 1)],
                    "dim_V": comp["dim_V"][1:], "rank_Dprime": {str(k): v for k, v in comp["rank_Dprime"].items()},
                    "pairing_full_rank": bool(full)}
        out["p0"] = U("p0_complement", complement)
    return out


def plan_certificate(params):
    """The work units of run_certificate in full mode (stage.plan)."""
    from .certificate import prime_plan
    extra = [("p0_complement", None)] if params.get("complement") else []
    return prime_plan(params["primes"] or [], params.get("ideals", 2), "closure at each ideal; R_w and D'_w at p0", extra=extra)


def check_certificate(C, rec, dim_U, wmax=5, log10_B=None):
    """Any certificate record of run_certificate (the 21-bit run of the paper or a 62-bit run of this repository): words of weight
    <= wmax; at every ideal (p, sqrt D) the ranks of W_w = dim U_w and no failure; every ideal a prime ideal of degree one, none
    twice; the primes of the record = those of its ideals, each with both ideals; the stated product of the primes is theirs and
    exceeds 2B, B = log10_B (the stage bound) when given, else the record's own bound (key "bound") if it carries one.  The
    statement 'Step 1, bound' (bound_statement) also counts the ideals of the stage certificate_extra."""
    from .certificate import check_ideals
    w = rec["wmax"]
    if w != wmax:
        raise AssertionError(f"the certificate is for words of weight <= {wmax}, not {w}")
    for i in rec["ideals"]:
        if i["rank_W"] != dim_U[:w + 1] or i["failures"] != 0:
            raise AssertionError(f"ideal over {i['p']}: ranks {i['rank_W']}, failures {i['failures']}")
    b = log10_B if log10_B is not None else (rec["bound"]["log10_B"] if rec.get("bound") else None)
    full = check_ideals(C.K, [(i["p"], (i["sqrtD"],)) for i in rec["ideals"]],
                        log10_2B=b + math.log10(2) if b is not None else None, stated_log10_product=rec.get("log10_product"))
    if sorted(int(p) for p in rec["primes"]) != sorted({int(i["p"]) for i in rec["ideals"]}) or set(full) != {int(p) for p in rec["primes"]}:
        raise AssertionError("the primes of the record, of its ideals and the complete primes disagree")


def compare_certificate(smoke, full):
    """A reduced run against the shipped record: ranks of W_w, closure, and at p0 the ranks of R_w and D'_w."""
    w = smoke["wmax"]
    for i in smoke["ideals"]:
        if i["rank_W"] != full["ideals"][0]["rank_W"][:w + 1] or i["failures"]:
            raise AssertionError(f"smoke run {i} disagrees with the record")
    if "p0" in smoke:
        s, f = smoke["p0"], full["p0"]
        sr, fr = s["rank_R_without_lowered"], f["rank_R_without_lowered"]
        t = len(sr)
        if sr != fr[:t] or not s["pairing_full_rank"]:
            raise AssertionError(f"rank R_w {sr} against {fr[:t]}")
        for k, v in s["rank_Dprime"].items():
            if k in f["rank_Dprime"] and f["rank_Dprime"][k] != v:
                raise AssertionError(f"rank D'_{k}: {v} against {f['rank_Dprime'][k]}")


# ------------------------------------------------------------------------------------------------ the bound B (Proposition ex-strong)
def _letter_vectors(C):
    """The letters of the certificate as integral K-vectors: the basis of h and the reduced integral basis of Y."""
    return [(KVec(C.K, x.co), 1) for x in C.h()] + [(KVec(C.K, y.co), 2) for y in C.Y_reduced()]


def extra_source(C, spec, S):
    """The extra vector x0 of R_2 (a lowered image): x0 = n_(1) a with n = the vector spec["n"] of the integral basis of h-perp
    (certificate.hperp_integral, in its order) and a the raising word spec["word"] = [[kind, index, mode], ...] on the vacuum
    (applied from the right; kind "h" or "Y": the basis of h or the reduced basis of Y), exactly over K.  Returns
    {"x0": KVec, "integral": den x0 as {key: integer tuple}, "den", "l1": max over the embeddings of |den x0|_1, "block": its torus
    weight, "n_block"}."""
    from . import certificate
    hp = certificate.hperp_integral(C.A, C.K, C.h(), S)
    b, nco = hp["vectors"][spec["n"]]
    lets = {"h": [KVec(C.K, x.co) for x in C.h()], "Y": [KVec(C.K, y.co) for y in C.Y_reduced()]}
    a = C.vacuum()
    for kind, i, m in reversed(spec["word"]):
        a = C.A.prod(lets[kind][i], m, a)
    if C.A.vweight(a) != 3:
        raise ValueError("the word must have weight 3")
    x0 = C.A.prod(KVec(C.K, nco), 1, a)
    if x0.iszero():
        raise ValueError("x0 = 0")
    ws = {S.weight_of(k) for k in x0.co}
    l1 = certificate.l1_upper(C.K, x0.co)
    return {"x0": x0, "integral": {k: tuple(int(c) for c in co) for k, co in x0.co.items()}, "den": x0.den, "l1": l1,
            "block": ws.pop(), "n_block": b, "hperp": hp}


def extra_source_ranks(C, E, spec, p, r):
    """At the ideal r over p: the rank of R_2 (the raising words of weight 2 on h-perp) in the block of x0 with and without x0,
    against dim V_2 - rank W_2 there (light)."""
    import numpy as np
    from . import modp
    S = E.sector(p)
    xs = extra_source(C, spec, E.sector(0))
    V1, full = hperp_rows(C, S, p, r)
    W = E.raising_spans(p, [r], [{(0, E.zero): np.ones((1, 1), dtype=np.uint64)}], 2)[0]
    R = E.raising_spans(p, [r], [{(1, b): M for b, M in V1.items()}], 2, lmin=2)[0]
    b = xs["block"]
    keys = S.keys(2, b)
    col = {S.algebra_key(k): i for i, k in enumerate(keys)}
    row = np.zeros((1, len(keys)), dtype=np.uint64)
    for k, co in xs["integral"].items():
        row[0, col[k]] = C.K.reduce(co, r, p)
    nW = W.get((2, b), np.zeros((0, len(keys)), np.uint64)).shape[0]
    sp = modp.Span(p, len(keys), base=np.ascontiguousarray(R.get((2, b), np.zeros((0, len(keys)), np.uint64))).copy())
    without = sp.rank()
    sp.append(row)
    sp.flush()
    short = [list(map(str, bb)) for bb in S.weights(2)
             if W.get((2, bb), np.zeros((0, 1))).shape[0] + R.get((2, bb), np.zeros((0, 1))).shape[0] < S.size(2, bb) and bb != b]
    return {"p": p, "ideal": list(r), "block": [str(x) for x in b], "block_size": len(keys), "rank_W2_block": nW,
            "rank_R2_block_without": without, "rank_R2_block_with": sp.rank(), "other_short_blocks": short,
            "pairing_full_rank": bool(full), "x0_den": xs["den"], "x0_l1": xs["l1"], "x0_coordinates": len(xs["integral"])}


def bound_zeta(wmax):
    """The letters zeta of the numbers (r's, zeta r 1): the weight-preserving letters y_(1) of Y on W_w, w < w_max (as in the
    proposition), and the zero modes x_(0) of h on every W_w (R is enlarged by x0, which is not stable under them)."""
    def zeta(g, m, k):
        return (g >= 2 and m == g - 1 and k < wmax) or (g == 1 and m == 0)
    return zeta


def run_bound(C, params, spec):
    """The a priori bound B of Proposition ex-strong for C, w_max = params["wmax"]: the sources of R are the integral basis of
    h-perp and x0 (extra_source), the letters zeta those of bound_zeta (certificate.Engine.pairing_bound)."""
    from .certificate import Engine
    lets = [(dict(v.co), g) for v, g in _letter_vectors(C)]
    E = Engine(C.G, C.K, lets, params["wmax"], forms=C.forms)
    xs = extra_source(C, spec, E.sector(0))
    hp = xs["hperp"]
    rec = E.pairing_bound([(1, hp["l1"], 1), (2, xs["l1"], xs["den"])], zeta=bound_zeta(params["wmax"]),
                          log=lambda m: print(m, flush=True))
    rec.update({"source": "computed", "x0": {"spec": spec, "den": xs["den"], "l1": xs["l1"], "block": [str(x) for x in xs["block"]]},
                "hperp": {"dim": hp["dim"], "l1": hp["l1"], "abs_max": hp["abs_max"]}})
    return rec


def check_bound(C, rec, spec, wmax=5):
    """A bound record of run_bound: B recomputed from its norm entries; the acting letters are those of the certificate; the
    letters zeta are exactly those of bound_zeta; the sources are the integral basis of h-perp and x0, recomputed exactly here
    (light); w_max as stated."""
    from . import certificate
    if rec["wmax"] != wmax:
        raise AssertionError(f"the bound is for words of weight <= {rec['wmax']}, not {wmax}")
    lets = _letter_vectors(C)
    if [(m["role"], m["g"]) for m in rec["meta"]] != [("letter", g) for _, g in lets]:
        raise AssertionError("the acting vectors of the bound are not the letters of the certificate")
    z = bound_zeta(wmax)
    for e in rec["entries"]:
        g = rec["meta"][e["i"]]["g"]
        if e["zeta"] != bool(e["kt"] >= 1 and e["m"] >= g - 1 and z(g, e["m"], e["k"])):
            raise AssertionError(f"entry {e}: the zeta flag differs from bound_zeta")
        if not (e["kt"] > e["k"] or e["zeta"]):
            raise AssertionError(f"entry {e} is neither raising nor a letter zeta")
    if rec["x0"]["spec"] != spec:
        raise AssertionError("the extra source of the record is not the one of the construction")
    from .sector import Sector
    S = Sector(C.G, C.forms, lmax=2)
    xs = extra_source(C, spec, S)
    hp = xs["hperp"]
    want = [(1, hp["l1"]), (2, xs["l1"])]
    got = [(s["w"], s["l1"]) for s in rec["sources"]]
    if len(got) != 2 or any(a != c or abs(b - d) > 1e-9 * max(1.0, b) for (a, b), (c, d) in zip(want, got)) \
            or rec["sources"][1]["den"] != xs["den"]:
        raise AssertionError(f"the sources of the record {got} differ from the recomputed ones {want}")
    return certificate.check_bound_record(rec, C.G, zeta=bound_zeta(wmax))


def compare_bound(smoke, full):
    from .certificate import compare_bound_records
    compare_bound_records(smoke, full)


def check_extra_source(rec):
    """The record of extra_source_ranks: x0 raises the rank of R_2 by one in its block, to dim V_2 - rank W_2 there, and no other
    block of weight 2 is short."""
    if rec["other_short_blocks"] or not rec["pairing_full_rank"]:
        raise AssertionError("another block of weight 2 is short, or the h-perp rows are not the reduction of the exact h-perp")
    if rec["rank_R2_block_with"] != rec["rank_R2_block_without"] + 1 or \
            rec["rank_R2_block_with"] + rec["rank_W2_block"] != rec["block_size"]:
        raise AssertionError(f"x0 does not complete R_2: {rec}")


def check_certificate_extra(C, rec, dim_U, wmax=5):
    """The closure at the added prime ideals (or the placeholder: "source" pending before they are run, or "not needed ..." when the
    primes of the certificate already exceed 2B; no ideal): ranks of W_w =
    dim U_w, no failure, every ideal of degree one, both ideals of each prime present."""
    from .certificate import check_ideals
    if rec.get("source") == "pending" or rec.get("source", "").startswith("not needed"):
        if rec["ideals"]:
            raise AssertionError("a pending (or not needed) record lists ideals")
        return
    if rec["wmax"] != wmax:
        raise AssertionError(f"words of weight <= {wmax} needed")
    for i in rec["ideals"]:
        if i["rank_W"] != dim_U[:wmax + 1] or i["failures"] != 0:
            raise AssertionError(f"ideal over {i['p']}: ranks {i['rank_W']}, failures {i['failures']}")
    full = check_ideals(C.K, [(i["p"], (i["sqrtD"],)) for i in rec["ideals"]])
    if set(full) != {int(p) for p in rec["primes"]}:
        raise AssertionError("an added prime lacks one of its ideals")


def bound_statement(C, ct, extra, bd, primes_needed_21):
    """The values of the statement 'Step 1, bound': B, the complete primes of the certificate and of the added ideals, their
    product and whether it exceeds 2B."""
    from .certificate import check_ideals
    pairs = [(i["p"], (i["sqrtD"],)) for i in ct["ideals"]] + [(i["p"], (i["sqrtD"],)) for i in extra.get("ideals", [])]
    full = check_ideals(C.K, pairs)
    lp = sum(math.log10(p) for p in full)
    return {"log10_B": round(bd["log10_B"], 2), "log10_2B": round(bd["log10_B"] + math.log10(2), 2), "primes": len(full),
            "log10_product": round(lp, 2), "exceeds_2B": lp > bd["log10_B"] + math.log10(2), "primes_needed_21bit": primes_needed_21}
