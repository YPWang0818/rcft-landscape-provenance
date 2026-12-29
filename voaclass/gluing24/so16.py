"""so(16) at level 3: the partner VOA P = D8,3 + D8,3(J), counts of affine highest-weight vectors in a graded module, and the
lower bound on the grade of a weight in the two hosts that are not fermionic.

Weights of so(16) = D8 are written in the orthogonal basis (Bourbaki): simple roots e_i - e_{i+1} (i < 8) and e_7 + e_8,
omega_8 = (1/2, ..., 1/2), omega_7 = (1/2, ..., 1/2, -1/2), rho = (7, 6, ..., 1, 0), h^vee = 14.  In the code a weight is its
doubled coordinate tuple (2 mu_i, integers).
"""
from fractions import Fraction
from functools import lru_cache

from .. import affine
from .fermions import UNIT, minimal_grades

RANK = 8
LEVEL = 3
H_DUAL = 14
RHO2 = tuple(2 * (RANK - 1 - i) for i in range(RANK))            # 2 rho


def orthogonal(dynkin):
    """2 mu in the orthogonal basis for the weight of D8 with the given Dynkin labels (a_1, ..., a_8)."""
    a = tuple(dynkin)
    half = a[6] + a[7]
    mu = [2 * sum(a[i:6]) + half for i in range(6)] + [half, a[7] - a[6]]
    return tuple(mu)


def dynkin(mu2):
    """Dynkin labels of the weight mu = mu2 / 2 (inverse of `orthogonal`)."""
    a = [(mu2[i] - mu2[i + 1]) // 2 for i in range(7)] + [(mu2[6] + mu2[7]) // 2]
    assert orthogonal(a) == tuple(mu2)
    return tuple(a)


@lru_cache(maxsize=None)
def dimension(lam2):
    """The dimension of the irreducible representation of so(16) with highest weight lambda = lam2 / 2 (Weyl's formula in
    the orthogonal basis: prod_{i<j} (l_i^2 - l_j^2) / (r_i^2 - r_j^2), l = lambda + rho, r = rho), in integers."""
    L = [x + r for x, r in zip(lam2, RHO2)]
    num = den = 1
    for i in range(RANK):
        for j in range(i + 1, RANK):
            num *= L[i] * L[i] - L[j] * L[j]
            den *= RHO2[i] * RHO2[i] - RHO2[j] * RHO2[j]
    assert num % den == 0
    return num // den


def mirror(mu2):
    """The image of a weight under the outer automorphism of so(16) (omega_7 <-> omega_8): the last coordinate changes sign."""
    return tuple(mu2[:-1]) + (-mu2[-1],)


# ---------------------------------------------------------------------------------------------------------------------
# the partner VOA
# ---------------------------------------------------------------------------------------------------------------------

def spinor_current(labels):
    """The fusion with the simple current J = 3 omega_8 of D8,3 on Dynkin labels: the automorphism a_i <-> a_{8-i} of the
    extended diagram (a_0 = 3 - a_1 - 2 (a_2 + ... + a_6) - a_7 - a_8).  This is the standard action of the spinor simple
    current of D_n, n even (an input; `partner_modules` checks that it is an involution of the level-3 weights and that
    J (0) = 3 omega_8 has conformal weight 3)."""
    a = tuple(labels)
    a0 = LEVEL - a[0] - 2 * sum(a[1:6]) - a[6] - a[7]
    ext = (a0,) + a
    return tuple(ext[8 - i] for i in range(1, 9))


@lru_cache(maxsize=None)
def partner_modules():
    """The irreducible modules of P = D8,3 + D8,3(J), the extension of L_so(16)(3) by its simple current J = 3 omega_8 of
    conformal weight 3: the J-orbits {lambda, J lambda} of the level-3 weights with h(J lambda) - h(lambda) integral (J has
    no fixed point, the level being odd).  Returns a tuple of dicts {"weights": (Dynkin labels of the orbit), "h": the
    conformal weights of the two constituents, "h_min"}; P has 10 modules and central charge 360/17."""
    rd = affine.root_data("D", RANK)
    weights = affine.level_weights(rd, LEVEL)
    wset = set(weights)
    assert all(spinor_current(a) in wset and spinor_current(spinor_current(a)) == a for a in weights)
    assert spinor_current((0,) * 8) == (0,) * 7 + (3,)
    assert affine.conformal_weight(rd, (0,) * 7 + (3,), LEVEL) == 3
    seen, out = set(), []
    for a in weights:
        if a in seen:
            continue
        b = spinor_current(a)
        if b == a:
            raise ArithmeticError("unexpected fixed point of the spinor current")
        seen.update((a, b))
        ha, hb = (affine.conformal_weight(rd, x, LEVEL) for x in (a, b))
        if (ha - hb).denominator == 1:
            orbit = tuple(sorted(((ha, a), (hb, b))))
            out.append({"weights": tuple(x for _, x in orbit), "h": tuple(h for h, _ in orbit), "h_min": orbit[0][0]})
    return tuple(sorted(out, key=lambda m: (m["h_min"], m["weights"])))


def partner_central_charge():
    return affine.central_charge(affine.root_data("D", RANK), LEVEL)


# ---------------------------------------------------------------------------------------------------------------------
# affine highest-weight vectors
# ---------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def alternating_window(lam2, n, top_grade=3):
    """The terms of the alternating sum that counts the highest-weight vectors of weight lambda = lam2 / 2 at grade n.

    Let M be a graded module of the affine algebra of so(16) at level k that is a direct sum of integrable highest-weight
    modules, with weight multiplicities mult_M(mu, m) (m the grade), and let b(lambda, n) be the number of independent
    affine highest-weight vectors of weight lambda at grade n, lambda dominant with (lambda, theta) <= k.  Multiplying the
    character by the Weyl-Kac denominator and reading off the coefficient at the dominant affine weight gives

        b(lambda, n) = sum_{w in affine Weyl group} eps(w) mult_M(lambda + rho - rho_w, n - d_w),

    where (rho_w, h^vee, -d_w) = w (rho, h^vee, 0):  rho_w = w_0 rho + h^vee beta runs once through the signed
    permutations w_0 of rho with an even number of sign changes, translated by h^vee beta, beta in the root lattice
    (integer coordinates with even sum), d_w = (|rho_w|^2 - |rho|^2) / (2 h^vee) >= 0 and eps(w) = det w_0.  The terms with
    d_w = 0 are those of the finite Weyl group: their sum is the multiplicity of the finite irreducible representation
    lambda in M_n; the others remove the descendants of highest-weight vectors of lower grade.

    Only finitely many terms can be nonzero for the modules of `fermions`: mult(mu, m) = 0 unless
    sum_i minimal_grades[2 mu_i] <= 8 m, and the search keeps exactly the w with sum_i minimal_grades[2 mu_i] <= 8 (n - d_w).
    Returns {(sorted 2 mu, grade n - d_w): sum of eps(w)} (the multiplicities are symmetric in the coordinates)."""
    if not 0 <= n <= top_grade:
        raise ValueError("grade outside the computed range")
    emin = minimal_grades(UNIT * top_grade)
    xmax = max(abs(x) for x in emin)
    budget = UNIT * n
    rho_norm = sum(x * x for x in RHO2)
    out = {}
    used = [False] * RANK
    perm = [0] * RANK
    mu = [0] * RANK

    def rec(i, cost, beta_sum, norm):
        if i == RANK:
            if beta_sum % 2:
                return
            num = norm - rho_norm                       # 4 (|rho_w|^2 - |rho|^2) = 8 h^vee d
            assert num >= 0 and num % (8 * H_DUAL) == 0
            d = num // (8 * H_DUAL)
            if cost > UNIT * (n - d):
                return
            inv = sum(1 for x in range(RANK) for y in range(x) if perm[y] > perm[x])
            key = (tuple(sorted(mu)), n - d)
            out[key] = out.get(key, 0) + (-1 if inv % 2 else 1)
            return
        c = lam2[i] + RHO2[i]
        for j in range(RANK):
            if used[j]:
                continue
            for s in ((1, -1) if RHO2[j] else (1,)):      # the sign of the coordinate 0 is fixed by the parity of the signs
                base = c - s * RHO2[j]
                # x = base - 2 h^vee beta (doubled coordinates) with |x| <= xmax
                for beta in range(-((xmax - base) // (2 * H_DUAL)), (base + xmax) // (2 * H_DUAL) + 1):
                    x = base - 2 * H_DUAL * beta
                    e = emin.get(x)
                    if e is None or cost + e > budget:
                        continue
                    used[j] = True
                    perm[i] = j
                    mu[i] = x
                    v = c - x                                # 2 (rho_w)_i
                    rec(i + 1, cost + e, beta_sum + beta, norm + v * v)
                    used[j] = False

    rec(0, 0, 0, 0)
    return {k: v for k, v in out.items() if v}


def highest_weight_vectors(host, lam2, n, affine_count=True):
    """The number of independent highest-weight vectors of weight lambda = lam2 / 2 at grade n in `host` (an object with
    `mult(mu2, grade)`, e.g. `fermions.Host`) for the diagonal so(16) at level 3: affine highest-weight vectors by default,
    highest-weight vectors of the finite-dimensional so(16) (the multiplicity of the irreducible representation lambda in
    the grade-n space) with affine_count=False.  lambda must be dominant; an affine highest-weight vector has an
    integrable weight, (lambda, theta) = lambda_1 + lambda_2 <= 3, and for other lambda the affine count is 0 without
    computation (the alternating sum is the count only at dominant affine weights).  Exact integer arithmetic; see
    `alternating_window`."""
    lam2 = tuple(lam2)
    if not all(lam2[i] >= lam2[i + 1] for i in range(RANK - 1)) or lam2[RANK - 2] + lam2[RANK - 1] < 0:
        raise ValueError("the weight is not dominant")
    if affine_count and lam2[0] + lam2[1] > 2 * LEVEL:
        return 0
    tot = 0
    for (mu2, g), sign in alternating_window(lam2, n, host.fock.top_grade).items():
        if affine_count or g == n:
            tot += sign * host.mult(mu2, g)
    if tot < 0:
        raise ArithmeticError("negative number of highest-weight vectors")
    return tot


def dominant_weights(n, top_grade=3):
    """Every dominant weight (doubled coordinates) that can occur at grade n in a product of three blocks."""
    emin = minimal_grades(UNIT * top_grade)
    budget = UNIT * n
    out = []

    def rec(prefix, cost):
        if len(prefix) == RANK:
            out.append(tuple(prefix))
            return
        for x in sorted(emin, reverse=True):
            if prefix and (x > prefix[-1] or (x - prefix[-1]) % 2):
                continue
            if len(prefix) == RANK - 1:
                if prefix and abs(x) > prefix[-1]:
                    continue
            elif x < 0:
                continue
            if cost + emin[x] <= budget:
                rec(prefix + [x], cost + emin[x])

    rec([], 0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# hosts that are not fermionic: a lower bound on the grade of a weight
# ---------------------------------------------------------------------------------------------------------------------

def _best(values):
    values = [v for v in values if v is not None]
    return min(values) if values else None


def _nearest(coset, center, cost, radius=6):
    """min of cost(b) over b in coset + Z, |b - center| <= radius, with the minimizer inside the window (the costs used here
    are convex quadratics in b, so an interior minimizer of the window is the global one)."""
    start = center.numerator // center.denominator
    pts = [coset + start + j for j in range(-radius, radius + 1)]
    vals = [cost(b) for b in pts]
    k = vals.index(min(vals))
    assert 0 < k < len(pts) - 1
    return vals[k]


@lru_cache(maxsize=None)
def _level_data(series, n, k):
    """((Dynkin labels, conformal weight, |lambda|^2), ...) over the integrable weights of level k."""
    rd = affine.root_data(series, n)
    out = []
    for lab in affine.level_weights(rd, k):
        w = rd.weight(lab)
        out.append((tuple(lab), affine.conformal_weight(rd, lab, k), Fraction(rd.inner(w, w))))
    return tuple(out)


def grade_bound_e8_b8(mu2):
    """Lower bounds on the grade at which the weight mu = mu2 / 2 of the diagonal so(16) can occur in a module of
    E8,2 (x) B8,1 of integral conformal weight.

    Statement used: in the integrable module L_k(lambda) of an affine algebra every weight nu occurs at L_0-eigenvalue
    >= h_lambda + (|nu|^2 - |lambda|^2) / (2 k) (Kac, Infinite-dimensional Lie algebras, Chapter 11: (Lambda|Lambda) >=
    (Nu|Nu) for every affine weight Nu of the integrable highest-weight module L(Lambda)).  The so(16) of index 3 is the diagonal of the regular D8 of E8 and of so(16) in so(17) (see
    `schellekens`), so mu = nu_E + nu_B with nu_B in lambda_B + Z^8 (root lattice of B8) and nu_E = mu - nu_B, which is
    relaxed to an arbitrary vector.  For each pair (lambda_E, lambda_B) of level (2, 1) with h_E + h_B integral the function
    returns  min over nu_B of  h_E + h_B + (|mu - nu_B|^2 - |lambda_E|^2) / 4 + (|nu_B|^2 - |lambda_B|^2) / 2,  an exact
    minimum coordinate by coordinate.  Returns {(Dynkin labels of lambda_E, of lambda_B): bound}."""
    mu = [Fraction(x, 2) for x in mu2]
    out = {}
    for le, he, ne in _level_data("E8", None, 2):
        for lb, hb, nb in _level_data("B", 8, 1):
            if (he + hb).denominator != 1:
                continue
            const = he + hb - ne / 4 - nb / 2
            coset = Fraction(lb[7] % 2, 2)               # the spinor class of B8 has half-integral coordinates
            tot = const
            for m in mu:
                tot += _nearest(coset, m, lambda b, m=m: (m - b) ** 2 / 4 + b * b / 2)
            out[(tuple(le), tuple(lb))] = tot
    return out


def grade_bound_a15_d9(mu2):
    """Lower bounds on the grade at which the weight mu = mu2 / 2 of the diagonal so(16) can occur in a module of
    A15,1 (x) D9,1 of integral conformal weight.

    The so(16) of index 3 acts on the 16 of sl(16) and on the first 16 coordinates of the vector of so(18) (see
    `schellekens`): its Cartan element x is diag(x, -x) in sl(16) and (x, 0) in so(18), so a weight (alpha, delta), alpha in
    R^16 with zero sum, delta in R^9, restricts to mu_i = alpha_i - alpha_{i+8} + delta_i.  In the level-1 modules of class
    [m] of A15 (alpha_i in Z - m/16) and of D9 (delta in Z^9 or (Z + 1/2)^9) the bound of `grade_bound_e8_b8` reads
    L_0 >= (|alpha|^2 + |delta|^2) / 2.  For each pair of classes of integral conformal weight the function returns the
    minimum of this over all (alpha, delta) with the given restriction and coordinates in the right cosets (the conditions
    sum alpha_i = 0 and on the parity of delta are dropped), or None when no such vector exists.  Returns
    {(m, Dynkin labels of the D9 weight): bound or None}."""
    mu = [Fraction(x, 2) for x in mu2]
    out = {}
    for la, ha, _ in _level_data("A", 15, 1):
        m = sum((i + 1) * x for i, x in enumerate(la))
        for ld, hd, _ in _level_data("D", 9, 1):
            if (ha + hd).denominator != 1:
                continue
            ca = Fraction(-m, 16) % 1
            cd = Fraction((ld[7] + ld[8]) % 2, 2)
            tot = cd * cd / 2                                    # the ninth coordinate of delta: |delta_9| >= cd
            for x in mu:
                best = _pair_minimum(ca, cd, x)
                if best is None:
                    tot = None
                    break
                tot += best
            out[(m % 16, tuple(ld))] = tot
    return out


@lru_cache(maxsize=None)
def _pair_minimum(ca, cd, x):
    """min of (alpha^2 + alpha'^2 + delta^2) / 2 over alpha, alpha' in ca + Z and delta in cd + Z with
    alpha - alpha' + delta = x; None when there is no such triple.  t = alpha - alpha' is an integer, so delta = x - t."""
    if (x - cd).denominator != 1:
        return None
    best = None
    for t in range(-8, 9):
        # for a fixed integer t the minimum of alpha^2 + (alpha - t)^2 over alpha in ca + Z
        pair = _nearest(ca, Fraction(t, 2), lambda a, t=t: a * a + (a - t) ** 2)
        val = (pair + (x - t) ** 2) / 2
        if best is None or val < best:
            best = val
    assert best < (8 - abs(x)) ** 2 / 2                          # outside the window (x - t)^2 / 2 alone is larger
    return best


def weight_bound(mu2_list, grade=3):
    """The check of step (3) of the argument: no vector of one of the given so(16)-weights occurs at a grade <= `grade` in a module of
    integral conformal weight of E8,2 (x) B8,1 or of A15,1 (x) D9,1 (hence in the holomorphic VOAs with these weight-one
    algebras).  Returns {"E8,2 B8,1": smallest bound, "A15,1 D9,1": smallest bound, "holds": bool, "sectors": {...}}; a
    bound None means that the weight does not occur at all."""
    res = {"sectors": {}}
    for name, fn in (("E8,2 B8,1", grade_bound_e8_b8), ("A15,1 D9,1", grade_bound_a15_d9)):
        sectors = {}
        for mu2 in mu2_list:
            for key, v in fn(mu2).items():
                sectors[(tuple(mu2),) + key] = v
        res["sectors"][name] = sectors
        res[name] = _best(sectors.values())
    res["holds"] = all(res[name] is None or res[name] > grade for name in ("E8,2 B8,1", "A15,1 D9,1"))
    return res
