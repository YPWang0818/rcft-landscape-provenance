"""
Certified upper bounds on the dimension of a space of vector-valued modular forms of even weight k >= 0 (ball arithmetic).

The space.  S (P x P, invertible), exponents e_i (one per component, all > -1), a row map i -> r(i) (components of one row have
the same exponent and equal coefficients), an even weight k >= 0 (default 0):

    V = { F holomorphic on H :  F(-1/tau) = tau^k S F(tau),  F_i(tau) = sum_{m >= 0} a_{r(i),m} q^(m + e_i) },

for k = 0 the space that voaclass.vvmf.engine.solution_space computes by a numerical null space.  (For a unitary symmetric S with
S^2 = C and rows made of C-orbits, S, S^-1 and conj(S) agree on the vectors with equal entries in a row, so the dual
representation of a weight-2 residue test can be given by the same S.)

The bound.  Fix y0 in (0, 1/2) (default 1/4), rho = y0 / (1/4 + y0^2) > y0, and M0 = sup_x max_i |F_i(x + i y0)| (finite: F is
continuous and |F_i(tau + 1)| = |F_i(tau)|).  Fourier coefficients on the horocycle give |a_{k,m}| <= e^(2 pi (m + e_k) y0) M0,
and F(tau) = tau^-k S^-1 F(s), s = -1/tau, tau = x + i y0, Im s in [rho, 1/y0], |tau|^-k <= y0^-k, gives

    M0 <= B ||u||_inf,   B = sigma / (1 - sigma delta) * max_k sum_{m < N} gamma_{k,m},

with sigma = y0^-k ||S^-1||_inf, delta = max_k sum_{m >= N} e^(-2 pi (m + e_k)(rho - y0)) (required: sigma delta < 1),
gamma_{k,m} = e^(pi (m + e_k)) max(e^(-2 pi (m + e_k) rho), e^(-2 pi (m + e_k) / y0)), and the unknowns
u_{r,m} = a_{r,m} e^(-pi (m + e_r)), m < N.  In particular F = 0 when u = 0 (F vanishes on a horocycle).

The equations are those of Hejhal's method (c-src/vvmf/vvmf_hejhal.c), now with their errors bounded.  For every component i
and level n < N, the discrete Fourier transform over J points t_j = x_j + i/2, x_j = (j + 1/2)/J - 1/2, of
e(-(n + e_i) x_j) F_i(t_j), with F_i(t_j) = s_j^k sum_k S^-1_{ik} F_k(s_j), s_j = -1/t_j (exact rationals), Im s_j in [1, 2],
|s_j| <= 2, reads

    (L u)_{i,n} = u_{r(i),n} - sum_k S^-1_{ik} sum_{m < N} u_{r(k),m} e^(pi (m + e_k)) W_{(i,n),(k,m)} = E_{i,n},
    W_{(i,n),(k,m)} = (1/J) sum_j e(-(n + e_i) x_j) s_j^k e((m + e_k) s_j),

    |E_{i,n}| <= eta_{i,n} M0,  eta_{i,n} = sum_{l >= 1} e^(-pi (1 - 2 y0)(n + l J + e_i))                  (aliasing)
                                           + 2^k sum_k |S^-1_{ik}| sum_{m >= N} e^(-2 pi (1 - y0)(m + e_k))    (truncation).

L has P N rows and R N columns.  Choose d "free" columns and a square submatrix M = L[I, not free] of size R N - d.  If
M is invertible (certified in ball arithmetic) and kappa = ||M^-1||_inf * B * max_I eta < 1, then the map F -> (its
coefficients at the free positions) is injective on V, so dim V <= d.  Proof: a non-zero F in its kernel has u != 0 and
u_free = 0, so ||u||_inf = ||u_keep||_inf <= ||M^-1|| ||E_I||_inf <= kappa ||u||_inf < ||u||_inf.

Given the values of the free coefficients of an F in V, the same inequality encloses every other coefficient a_{r,m}, m < N
(`enclose`): u_keep = M^-1 (E_I - L[I, free] u_free) with ||E_I|| <= kappa' max(||u_free||, ||c|| / (1 - kappa)).  When dim V = d
is known from elsewhere (a dimension formula), the map is a bijection and every choice of free values is taken by one F in V.

    dimension_bound(S, exps, row_of, d, free=None, N=16, ..., weight=0) -> {"certified", "kappa_log10", ...}  (+ "certificate")
    enclose(cert, values)                                               -> {(r, m): acb ball of a_{r,m}} for every m < N

The column and row choices come from pivoted QR of the midpoint matrix in double precision; they are heuristics only: what
is certified is the inverse of the chosen ball matrix.
"""
import math
import time
from fractions import Fraction

import numpy as np


def _arb_q(x):
    from flint import arb, fmpq
    x = Fraction(x)
    return arb(fmpq(x.numerator, x.denominator))


def _e_rat(x):
    """e(x) = exp(2 pi i x) for a rational x, as an acb ball."""
    from flint import acb
    return acb(2 * _arb_q(x)).exp_pi_i()


def _geom_tail(first_exponent, step):
    """sum_{l >= 0} e^(-first_exponent - l step) for arb first_exponent, step > 0 (an arb)."""
    return (-first_exponent).exp() / (1 - (-step).exp())


class ApproxInverse:
    """A certified use of an approximate inverse X (double precision) of a ball matrix M: with R = 1 - X M and
    ||R||_inf <= q < 1, M is invertible and ||M^-1||_inf <= ||X||_inf / (1 - q) =: norm, since M^-1 = (1 - R)^-1 X.

    q is found in double arithmetic with a proved bound.  Let D be the double matrix `mid`, |M - D| <= E entrywise (E: the radius
    of the ball and the rounding of its midpoint), u = 2^-53, and |z| read as |Re z| + |Im z|.  The computed product P of the n x n
    complex matrices X and D satisfies |P - X D| <= 4 (n + 4) u |X||D| entrywise, whatever the order of the summation and with or
    without fused operations (the bound gamma_m = m u / (1 - m u) for sums of 2 n products, doubled to cover its denominator).  So
    |R| <= |1 - P| + 4 (n + 4) u |X||D| + |X| E; the remaining roundings of this non-negative sum are covered by SAFE.

    `solve(b)`: from any approximate solution v, |M^-1 b - v|_inf <= ||X (b - M v)||_inf / (1 - q), in ball arithmetic; v is improved
    by v -> v + X (b - M v) until the residual stops shrinking.  X is None when q < 1 cannot be shown."""

    SAFE = 1 + 2.0 ** -20

    def __init__(self, M, mid):
        from flint import acb, acb_mat, arb
        self.M, self.n, self.X, self.q, self.norm = M, M.nrows(), None, None, None
        n = self.n
        if n == 0:
            self.X, self.q, self.norm = acb_mat(0, 0), arb(0), arb(0)
            return
        try:
            X = np.linalg.inv(mid)
        except np.linalg.LinAlgError:
            return
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(mid))):
            return
        size = lambda Z: np.abs(Z.real) + np.abs(Z.imag)                                                       # noqa: E731
        rad = np.array([[float(z.real.rad()) + float(z.imag.rad()) for z in row] for row in M.tolist()])
        aX, aD = size(X), size(mid)
        E = (rad + 2.0 ** -51 * aD + 1e-300) * self.SAFE
        R = size(np.eye(n) - X @ mid) + 4 * (n + 4) * 2.0 ** -53 * (aX @ aD) * self.SAFE + (aX @ E) * self.SAFE
        q = float(np.max(np.sum(R, axis=1))) * self.SAFE
        if not q < 0.5:
            return
        self.X = acb_mat(n, n, [acb(float(z.real), float(z.imag)) for z in X.ravel()])
        self.q = arb(q)
        self.norm = (arb(float(np.max(np.sum(aX, axis=1))) * self.SAFE) / (1 - self.q)).upper()

    def full(self):
        """The ball matrix M^-1 (cubic in the size; only for callers that need every entry)."""
        return self.M.inv()

    def solve(self, b):
        """The balls of M^-1 b (b: one column of acb), at the working precision."""
        from flint import acb, acb_mat, arb
        n = self.n
        mid = lambda V: acb_mat(n, 1, [V[a, 0].mid() for a in range(n)])                                       # noqa: E731
        v, best, err = mid(self.X * b), None, None
        for _ in range(60):
            step = self.X * (b - self.M * v)
            e = (max((step[a, 0].abs_upper() for a in range(n)), default=arb(0)) / (1 - self.q)).upper()
            if err is not None and not e < err / 2:
                break
            best, err = v, e
            v = mid(v + step)
        pad = arb(0, err)
        return acb_mat(n, 1, [acb(best[a, 0].real + pad, best[a, 0].imag + pad) for a in range(n)])


def dimension_bound(S, exps, row_of, d, free=None, N=16, J=None, y0=Fraction(1, 4), prec=256, rows=None, weight=0):
    """
    Try to certify dim V <= d (module docstring; weight: an even k >= 0, F(-1/tau) = tau^k S F(tau)).  S: rows of acb (any precision; an enclosure of the exact S), exps: rational
    exponents (> -1), row_of: component -> row.  free: d pairs (row, level) whose coefficients determine F (default: chosen by
    pivoted QR); rows: the equations (component, level) of the minor (default: chosen by pivoted QR).

    Returns {"certified": bool, "d", "unknowns" (R N), "free", "N", "J", "y0", "prec", "sigma", "B", "eta", "inv_norm",
    "kappa_log10" (log10 of the certified upper bound of kappa; < 0 when certified), "reason" (when not certified),
    "seconds", "weight"} with floats rounded up; "certificate" holds the ball matrices for `enclose` (not JSON).
    """
    from flint import acb, acb_mat, arb, ctx
    import scipy.linalg as sla
    t0 = time.time()
    old = ctx.prec
    ctx.prec = prec
    try:
        exps = [Fraction(e) for e in exps]
        P, R = len(exps), max(row_of) + 1
        y0 = Fraction(y0)
        if not 0 < y0 < Fraction(1, 2):
            raise ValueError("y0 must lie in (0, 1/2)")
        if any(e <= -1 for e in exps):
            raise ValueError("exponents must be > -1")
        k_w = int(weight)
        if k_w != weight or k_w < 0 or k_w % 2:
            raise ValueError("the weight must be an even integer >= 0")
        eps = [None] * R
        for i in range(P):
            r = row_of[i]
            if eps[r] is None:
                eps[r] = exps[i]
            elif eps[r] != exps[i]:
                raise ValueError("components of one row have different exponents")
        J = J or 2 * N + 8
        n = R * N
        if not 0 <= d < n:
            raise ValueError("need 0 <= d < R N")
        pi = arb.pi()
        Sm = acb_mat(P, P)
        for i in range(P):
            for k in range(P):
                Sm[i, k] = acb(S[i][k])
        Sinv = Sm.inv()                                     # raises ZeroDivisionError if S is not certified invertible
        absS = [[Sinv[i, k].abs_upper() for k in range(P)] for i in range(P)]
        sigma = max(sum(row, arb(0)).upper() for row in absS) * _arb_q(1 / y0) ** k_w      # |tau|^-k <= y0^-k
        # the a priori bound M0 <= B ||u||_inf
        rho = y0 / (Fraction(1, 4) + y0 * y0)
        two_pi = 2 * pi
        delta = max(_geom_tail(two_pi * _arb_q(N + e) * _arb_q(rho - y0), two_pi * _arb_q(rho - y0)).upper() for e in exps)
        if not sigma * delta < 1:
            raise ValueError("sigma delta >= 1: raise N")
        gam = []
        for e in exps:
            s_ = arb(0)
            for m in range(N):
                x = _arb_q(m + e)
                g = (-two_pi * x * _arb_q(rho)).exp() if m + e >= 0 else (-two_pi * x / _arb_q(y0)).exp()
                s_ += (pi * x).exp() * g
            gam.append(s_.upper())
        B = (sigma / (1 - sigma * delta) * max(gam)).upper()
        # the error coefficients eta_{i,n}
        c_al = pi * _arb_q(1 - 2 * y0)
        c_tr = two_pi * _arb_q(1 - y0)
        tail = [(2 ** k_w * sum((absS[i][k] * _geom_tail(c_tr * _arb_q(N + exps[k]), c_tr) for k in range(P)), arb(0))).upper()
                for i in range(P)]                                  # |s_j|^k <= 2^k
        eta = {(i, nn): (_geom_tail(c_al * _arb_q(nn + J + exps[i]), c_al * J) + tail[i]).upper()
               for i in range(P) for nn in range(N)}
        # W' = W e^(pi (m + e_k)) by exponent classes: U (E N x J) times V (J x E N)
        classes = sorted(set(eps))
        E = len(classes)
        xs = [Fraction(2 * j + 1 - J, 2 * J) for j in range(J)]
        ss = []
        for x in xs:
            den = x * x + Fraction(1, 4)
            ss.append((-x / den, Fraction(1, 2) / den))        # s_j = -1/(x_j + i/2), exactly
        sk = [acb(_arb_q(sr), _arb_q(si)) ** k_w for sr, si in ss]       # s_j^k, exactly
        Um = acb_mat(E * N, J)
        Vm = acb_mat(J, E * N)
        for c, e in enumerate(classes):
            for m in range(N):
                for j, (x, (sr, si)) in enumerate(zip(xs, ss)):
                    Um[c * N + m, j] = _e_rat(-(m + e) * x) * sk[j] / J
                    # e((m + e) s) e^(pi (m + e)) = e((m + e) Re s) e^(-pi (m + e)(2 Im s - 1))
                    Vm[j, c * N + m] = _e_rat((m + e) * sr) * (-pi * _arb_q((m + e) * (2 * si - 1))).exp()
        W = Um * Vm
        cls_of = {e: c for c, e in enumerate(classes)}
        Sagg = [[sum((Sinv[i, k] for k in range(P) if row_of[k] == r), acb(0)) for r in range(R)] for i in range(P)]
        L = acb_mat(P * N, n)
        for i in range(P):
            ci = cls_of[exps[i]]
            for nn in range(N):
                for r in range(R):
                    cr = cls_of[eps[r]]
                    for m in range(N):
                        v = -Sagg[i][r] * W[ci * N + nn, cr * N + m]
                        if r == row_of[i] and m == nn:
                            v += 1
                        L[i * N + nn, r * N + m] = v
        Lmid = np.array([[complex(L[a, b].mid()) for b in range(n)] for a in range(P * N)])
        if free is None:
            _, _, piv = sla.qr(Lmid, pivoting=True, mode="economic")
            free_cols = sorted(int(c) for c in piv[n - d:]) if d else []
        else:
            free_cols = sorted(r * N + m for r, m in free)
            if len(set(free_cols)) != d:
                raise ValueError("need d distinct free positions")
        keep = [c for c in range(n) if c not in set(free_cols)]
        if rows is None:
            _, _, piv = sla.qr(Lmid[:, keep].T, pivoting=True, mode="economic")
            row_idx = sorted(int(a) for a in piv[:len(keep)])
        else:
            row_idx = sorted(i * N + nn for i, nn in rows)
            if len(row_idx) != len(keep):
                raise ValueError("need R N - d rows")
        out = {"d": d, "unknowns": n, "equations": P * N, "free": [[c // N, c % N] for c in free_cols], "N": N, "J": J,
               "y0": str(y0), "prec": prec, "sigma": _up(sigma), "B": _up(B), "weight": k_w}
        etamax = max(eta[(a // N, a % N)] for a in row_idx)
        out["eta"] = _up(etamax)
        M = acb_mat(len(keep), len(keep))
        for a, ra in enumerate(row_idx):
            for b, cb in enumerate(keep):
                M[a, b] = L[ra, cb]
        solver = ApproxInverse(M, Lmid[np.ix_(row_idx, keep)])
        if solver.X is None:
            out.update(certified=False, reason="the minor is not certified invertible", inv_norm=None, kappa_log10=None,
                       seconds=round(time.time() - t0, 2))
            return out
        inv_norm = solver.norm
        kappa = (inv_norm * B * etamax).upper()
        out["inv_norm"] = _up(inv_norm)
        out["kappa_log10"] = _log10_up(kappa)
        out["certified"] = bool(kappa < 1)
        if not out["certified"]:
            out["reason"] = "kappa >= 1 (a nearly singular minor, or N too small)"
        out["seconds"] = round(time.time() - t0, 2)
        out["certificate"] = {"L": L, "solver": solver, "rows": row_idx, "keep": keep, "free_cols": free_cols, "kappa": kappa,
                              "inv_norm": inv_norm, "eta": etamax, "B": B, "N": N, "eps": eps, "prec": prec}
        return out
    finally:
        ctx.prec = old


def enclose(res, values):
    """
    Enclosures of the coefficients of any F in V whose free coefficients are `values` ({(row, level): rational}, one per free
    position of the certified result `res`): {(row, level): acb} for every level < N.  The balls contain the coefficients of
    every such F (there is at most one).
    """
    from flint import acb, acb_mat, arb, ctx
    if not res.get("certified"):
        raise ValueError("not certified")
    c = res["certificate"]
    old = ctx.prec
    ctx.prec = c["prec"]
    try:
        N, eps, L = c["N"], c["eps"], c["L"]
        pi = arb.pi()
        scale = lambda col: (pi * _arb_q(col % N + eps[col // N])).exp()          # a = u e^(pi (m + e))
        vals = {}
        for (r, m), v in values.items():
            vals[r * N + m] = _arb_q(v)
        if sorted(vals) != c["free_cols"]:
            raise ValueError("values must be given exactly at the free positions")
        uf = {col: vals[col] / scale(col) for col in c["free_cols"]}
        k = len(c["keep"])
        rhs = acb_mat(k, 1)
        for a, ra in enumerate(c["rows"]):
            rhs[a, 0] = -sum((L[ra, col] * uf[col] for col in c["free_cols"]), acb(0))
        cv = c["solver"].solve(rhs)
        norm_free = max((abs(x).upper() for x in uf.values()), default=arb(0))
        norm_c = max(cv[a, 0].abs_upper() for a in range(k))
        Z = max(norm_free, (norm_c / (1 - c["kappa"])).upper())
        err = (c["kappa"] * Z).upper()
        out = {}
        for col in c["free_cols"]:
            out[(col // N, col % N)] = acb(vals[col])
        for a, col in enumerate(c["keep"]):
            z = cv[a, 0]
            ball = acb(z.real + arb(0, err), z.imag + arb(0, err))
            out[(col // N, col % N)] = ball * scale(col)
        return out
    finally:
        ctx.prec = old


def integer_in(ball, value):
    """Does the ball contain the integer `value` and no other integer (radius below 1/2 around it)?"""
    from flint import arb
    re, im = ball.real, ball.imag
    return bool(re.contains(arb(value)) and im.contains(0) and re.rad() < 0.5 and im.rad() < 0.5)


def excludes(ball, value):
    """Is the rational `value` certainly not in the ball?"""
    return not ball.contains(_arb_q(value))


def _up(x):
    """A float >= the upper bound of the ball x."""
    return math.nextafter(float(x.upper().mid()), math.inf) if x.is_finite() else math.inf


def _log10_up(x):
    from flint import arb
    if not x.is_finite():
        return math.inf
    if x.upper() <= 0:
        return -math.inf
    return round(float(x.upper().log_base(10).upper().mid()) + 0.005, 2)


def public(res):
    """The JSON-serializable part of a dimension_bound result."""
    return {k: v for k, v in res.items() if k != "certificate"}
