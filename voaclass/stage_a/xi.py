"""Step 1 of stage A: the fundamental matrix of a modular datum at its central charge (doc/stage-a.md, step 1).

Character vectors live on the reduced rows [vacuum | self-dual | one per conjugate pair] (Reduced): a character is the
same for a module and its conjugate.  Row j starts at the exponent Delta_j = h_j - c/24, where h_j is the lowest
conformal weight allowed for it (h_j in (0, 1) the spin, h_j = 1 for a non-vacuum primary of spin 0, h_0 = 0).  On the
reduced rows SL(2, Z) acts through the real matrix S'_{jk} = sum_{l in class(k)} S_{rep_j, l} and T' = diag exp(2 pi i Delta).

An exponent matrix Lambda = diag(Delta_j - s_j), s_j integers, is bijective (Bantay-Gannon) when the weight-zero vector-
valued modular functions with components in q^Lambda_j C[[q]] form a free C[J]-module of rank d; its basis is the
fundamental matrix

    Xi(tau) = q^Lambda (1 + chi q + sum_{n>=2} Xi[n] q^n),        Xi(-1/tau) = S' Xi(tau),

and every character vector is Z = Xi P for a constant vector P (for c < 24).  Xi is determined by (Lambda, chi) through
the exact recursion (xi_series)

    (n + Lambda_i - Lambda_j) Xi[n]_ij = sum_{m<n} [Xi[m] (f_{n-m} Lambda + g_{n-m} K)]_ij,    K_ij = (1 + Lambda_i - Lambda_j) chi_ij,

with f = (j - 984) Delta / E10 and g = Delta / E10, except at a resonance n + Lambda_i - Lambda_j = 0, where the right-hand side
must vanish and the entry is free (its value comes from S and is stored).

fundamental_matrix(R) finds a bijective Lambda and its chi:
  * the trace of a bijective Lambda is -(a_-/2 + (b_1 + 2 b_2)/3), a_- the multiplicity of -1 in S' and b_k that of
    exp(2 pi i k/3) in S' T'^-1 (multiplicities: traces of S', U = S'T'^-1 and U^2 as balls, each read as the unique
    integer in the ball);
  * candidates (lift_candidates): the standard lift Lambda in (-1, 0] if its trace is right, else the standard lift lowered
    by one on `gap` rows (at most twice per row), larger lowered Delta first;
  * for a candidate, every column of Xi is solved from S' X(tau) = conj X(tau) on the arc tau = exp(i theta),
    pi/3 < theta < pi/2, by least squares in ball arithmetic (solve_numeric); chi and the resonant entries are read off as
    rationals (limit_denominator) and accepted only when (Lambda, chi) satisfy the Riemann-Hilbert equations EXACTLY
    (rh_checks: B2 (B2 - 1/2) = 0, B3 (B3 - 1/3)(B3 - 2/3) = 0, Tr B2 = a_-/2, Tr B3^2 = (b_1 + 4 b_2)/9 with
    B2 = -(744 Lambda + K)/1728, B3 = (K - 984 Lambda)/1728) and the recursion is consistent at every resonance;
  * the candidate is accepted when, in addition, the S relation holds at points of the arc for the exact Xi to N terms
    (residual(R, fm): partial sums enclosed as balls, the tail is not bounded).  This is needed: the Riemann-Hilbert
    equations are invariant under conjugation by a matrix commuting with T', and so see the representation of Xi only up to
    that; the entries of chi at a resonance 1 + Lambda_i - Lambda_j = 0 drop out of them.

CharacterSpace(fm, R): the character vectors of the space.  Rows with s_j >= 1 need P_j = 0 and (Xi[n] P)_j = 0 for
1 <= n < s_j; the vacuum needs a_00 = 1.  The coordinates a are the principal coefficients a_{t,0} (rows with
Delta_t <= 0, t != 0); P = M a + p0 on the solution set, which also imposes C a + c0 = 0 (all exact).  rows(a, depth)
gives the coefficients a_{j,n} of Z = Xi P(a), and virasoro(rows) the Virasoro multiplicities (c > 1).
"""
import functools
import itertools
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction

from flint import acb, arb, arb_mat, ctx, fmpq, fmpq_mat

from . import atlas


# --- exact q-series -------------------------------------------------------------------------------------------------

def _sigma(n, k):
    return sum(d ** k for d in range(1, n + 1) if n % d == 0)


def _mul(a, b, N):
    out = [0] * (N + 1)
    for i, x in enumerate(a[:N + 1]):
        if x:
            for j, y in enumerate(b[:N + 1 - i]):
                if y:
                    out[i + j] += x * y
    return out


def _inv(a, N):
    out = [Fraction(0)] * (N + 1)
    out[0] = Fraction(1) / a[0]
    for n in range(1, N + 1):
        out[n] = -sum(a[k] * out[n - k] for k in range(1, min(n, len(a) - 1) + 1)) / a[0]
    return out


@functools.lru_cache(maxsize=None)
def fg_series(N):
    """f = (j - 984) Delta / E10 and g = Delta / E10 through q^N, exact (f_0 = 1, g_0 = 0, g_1 = 1)."""
    E4 = [1] + [240 * _sigma(n, 3) for n in range(1, N + 1)]
    E6 = [1] + [-504 * _sigma(n, 5) for n in range(1, N + 1)]
    E4c = _mul(_mul(E4, E4, N), E4, N)
    Delta = [Fraction(a - b, 1728) for a, b in zip(E4c, _mul(E6, E6, N))]
    iE10 = _inv([Fraction(x) for x in _mul(E4, E6, N)], N)
    f = _mul([Fraction(a) - 984 * b for a, b in zip(E4c, Delta)], iE10, N)
    g = _mul(Delta, iE10, N)
    assert f[0] == 1 and g[0] == 0 and g[1] == 1
    return tuple(f), tuple(g)


def _q(x):
    x = Fraction(x)
    return fmpq(x.numerator, x.denominator)


def _F(x):
    return Fraction(int(x.p), int(x.q))


# --- the reduced datum ----------------------------------------------------------------------------------------------

class Reduced:
    """The reduced rows of a datum (atlas.Datum) at its central charge c in (0, 8]: reps (Atlas index of the primary of each
    row), conj (charge conjugation on the primaries, exact from S-hat^2), w2 (1, or 2 for a pair), h, Delta, and S' as an
    arb_mat at `prec` bits."""

    def __init__(self, datum, prec=768):
        self.datum, self.prec = datum, prec
        F, S, r = datum.F, datum.S, datum.rank
        S2 = F.matmul(S, S)
        self.conj = [next(j for j in range(r) if S2[i][j] != 0) for i in range(r)]
        selfdual = [a for a in range(1, r) if self.conj[a] == a]
        pairs = [a for a in range(1, r) if self.conj[a] > a]
        self.reps = [0] + selfdual + pairs
        self.d = len(self.reps)
        self.w2 = [1] * (1 + len(selfdual)) + [2] * len(pairs)
        self.c = datum.c
        self.h = [Fraction(0)] + [datum.spins[a] if datum.spins[a] != 0 else Fraction(1) for a in self.reps[1:]]
        self.Delta = [x - self.c / 24 for x in self.h]
        with ctx.workprec(prec + 64):
            Sh = [[F.to_acb(x, prec + 64) for x in row] for row in S]
            D = sum((x.real * x.real for x in Sh[0]), arb(0)).sqrt()
            Sp = []
            for j in range(self.d):
                a = self.reps[j]
                row = []
                for k in range(self.d):
                    b = self.reps[k]
                    z = Sh[a][b] + (Sh[a][self.conj[b]] if self.conj[b] != b else 0)
                    if not abs(z.imag) < arb(2) ** (-prec // 2):
                        raise ValueError(f"{datum.atlas_id}: S' is not real")
                    row.append(z.real / D)
                Sp.append(row)
        self.Sp = arb_mat(Sp)

    @property
    def atlas_id(self):
        return self.datum.atlas_id


# --- multiplicities, trace and lifts --------------------------------------------------------------------------------

def _unique_int(ball):
    lo = math.floor(float(ball.lower())) - 1
    hi = math.ceil(float(ball.upper())) + 1
    hits = [k for k in range(lo, hi + 1) if ball.contains(k)]
    return hits[0] if len(hits) == 1 else None


def multiplicities(R, prec=512):
    """((#(+1), #(-1)) of S', (#1, #omega, #omega^2) of U = S' T'^-1), each the unique integer in a ball."""
    d = R.d
    with ctx.workprec(prec):
        Tinv = [acb(-2 * arb(_q(x))).exp_pi_i() for x in R.Delta]
        Sp = [[acb(R.Sp[i, j]) for j in range(d)] for i in range(d)]
        U = [[Sp[i][j] * Tinv[j] for j in range(d)] for i in range(d)]
        trS = sum((Sp[i][i] for i in range(d)), acb(0))
        trU = sum((U[i][i] for i in range(d)), acb(0))
        trU2 = sum((U[i][k] * U[k][i] for i in range(d) for k in range(d)), acb(0))
        w = acb(arb(2) / 3).exp_pi_i()
        am = _unique_int(((d - trS) / 2).real)
        b = [_unique_int(((d + trU * w ** (-k) + trU2 * w ** (-2 * k)) / 3).real) for k in range(3)]
    if am is None or None in b or sum(b) != d:
        raise ValueError(f"{R.atlas_id}: eigenvalue multiplicities of S' or S'T'^-1 not decided")
    return (d - am, am), tuple(b)


def trace_target(mult):
    (_, am), b = mult
    return -(Fraction(am, 2) + Fraction(b[1] + 2 * b[2], 3))


def lift_candidates(Delta, target, max_candidates=64):
    """[(Lambda, s, rule)]: the standard lift Lambda in (-1, 0] if its trace is the target; otherwise the standard lift lowered
    by one on `gap` rows (at most twice per row), the lowerings of larger sum of lowered Delta first."""
    std = [x - math.ceil(x) for x in Delta]
    gap = sum(std) - target

    def make(lower, rule):
        Lam = [x - k for x, k in zip(std, lower)]
        return Lam, [int(D - L) for D, L in zip(Delta, Lam)], rule
    if gap == 0:
        return [make([0] * len(Delta), "standard")]
    if gap.denominator != 1 or gap < 0:
        return []
    g, d = int(gap), len(Delta)
    cands = []

    def rec(j, left, cur):
        if len(cands) > 20000:
            return
        if j == d:
            if left == 0:
                cands.append((sum(Delta[k] * cur[k] for k in range(d)), list(cur)))
            return
        for k in range(0, min(2, left) + 1):
            cur.append(k)
            rec(j + 1, left - k, cur)
            cur.pop()
    rec(0, g, [])
    cands.sort(key=lambda t: -t[0])       # stable: ties keep the enumeration order
    out = []
    for _, lower in cands[:max_candidates]:
        out.append(make(lower, "lowered " + " ".join(f"{j}" + ("x2" if k > 1 else "") for j, k in enumerate(lower) if k)))
    return out


# --- the recursion and the Riemann-Hilbert equations ----------------------------------------------------------------

class XiError(ValueError):
    pass


def xi_series(Lam, chi, N, resonant=None):
    """[Xi[0], ..., Xi[N]] as fmpq_mat, exact.  At a resonance n + Lambda_i - Lambda_j = 0 the right-hand side must vanish
    (else XiError: Lambda admits no such Xi) and the entry is resonant[(n, i, j)] (XiError if it is missing)."""
    resonant = resonant or {}
    d = len(Lam)
    f, g = fg_series(N + 2)
    L = fmpq_mat(d, d)
    K = fmpq_mat(d, d)
    for i in range(d):
        L[i, i] = _q(Lam[i])
        for j in range(d):
            K[i, j] = _q(Fraction(chi[i][j]) * (1 + Lam[i] - Lam[j]))
    Xi = [fmpq_mat([[1 if i == j else 0 for j in range(d)] for i in range(d)]),
          fmpq_mat([[_q(chi[i][j]) for j in range(d)] for i in range(d)])]
    for n in range(2, N + 1):
        rhs = fmpq_mat(d, d)
        for m in range(n):
            fm, gm = f[n - m], g[n - m]
            if fm == 0 and gm == 0:
                continue
            rhs = rhs + Xi[m] * (L * _q(fm) + K * _q(gm))
        new = fmpq_mat(d, d)
        for i in range(d):
            for j in range(d):
                fac = n + Lam[i] - Lam[j]
                if fac == 0:
                    if rhs[i, j] != 0:
                        raise XiError(f"resonance ({n},{i},{j}): the right-hand side {rhs[i, j]} does not vanish")
                    if (n, i, j) not in resonant:
                        raise XiError(f"resonance ({n},{i},{j}): no value")
                    new[i, j] = _q(resonant[(n, i, j)])
                else:
                    new[i, j] = rhs[i, j] / _q(fac)
        Xi.append(new)
    return Xi


def rh_checks(Lam, chi, mult):
    """The local Riemann-Hilbert equations and the trace conditions, exactly over Q."""
    d = len(Lam)
    (_, am), b = mult
    K = fmpq_mat([[_q(Fraction(chi[i][j]) * (1 + Lam[i] - Lam[j])) for j in range(d)] for i in range(d)])
    L = fmpq_mat([[_q(Lam[i]) if i == j else 0 for j in range(d)] for i in range(d)])
    I = fmpq_mat([[1 if i == j else 0 for j in range(d)] for i in range(d)])
    B2 = (L * fmpq(-744) - K) * fmpq(1, 1728)
    B3 = (K - L * fmpq(984)) * fmpq(1, 1728)
    zero = fmpq_mat(d, d)
    tr = lambda M: sum((M[i, i] for i in range(d)), fmpq(0))
    return {"local2": B2 * (B2 - I * fmpq(1, 2)) == zero,
            "local3": B3 * (B3 - I * fmpq(1, 3)) * (B3 - I * fmpq(2, 3)) == zero,
            "trB2": tr(B2) == fmpq(am, 2),
            "trB3sq": tr(B3 * B3) == fmpq(b[1] + 4 * b[2], 9)}


# --- the numerical solve --------------------------------------------------------------------------------------------

def _arb_to_fraction(x):
    m, e = x.mid().man_exp()
    m, e = int(m), int(e)
    return Fraction(m * 2 ** e) if e >= 0 else Fraction(m, 2 ** (-e))


def solve_numeric(R, Lam, N_cut=24, oversample=2.0, y_scale=0.9):
    """Every column of Xi from S' X(tau) = conj X(tau) at P points tau = exp(i theta), pi/3 < theta < pi/2 (the real and
    imaginary parts; theta and pi - theta give conjugate equations), unknowns Xi[n]_ij for 1 <= n <= N_cut weighted by
    exp(-2 pi (Lambda_i + n) y_scale); least squares through the normal equations at R.prec bits.  Returns X[n][i][j]
    (the midpoints, as Fractions) or None if the solve fails."""
    d, prec, Nc = R.d, R.prec, N_cut
    nunk = d * Nc
    P = math.ceil(oversample * nunk / (2.0 * d)) + 2
    with ctx.workprec(prec):
        pi = arb.pi()
        lam = [arb(_q(x)) for x in Lam]
        weight = [(-2 * pi * (lam[i] + n) * arb(str(y_scale))).exp() for i in range(d) for n in range(1, Nc + 1)]
        Sp = [[R.Sp[a, i] for i in range(d)] for a in range(d)]
        A, B = [], []
        for k in range(P):
            th = pi / 3 + (pi / 6) * arb(2 * k + 1) / (2 * P)
            tau = acb(th.cos(), th.sin())
            vals = [acb(2 * tau * (lam[i] + n)).exp_pi_i() for i in range(d) for n in range(1, Nc + 1)]
            kn = [acb(2 * tau * lam[j]).exp_pi_i() for j in range(d)]
            for a in range(d):
                re, im = [], []
                for i in range(d):
                    for n in range(1, Nc + 1):
                        u = i * Nc + (n - 1)
                        z = vals[u] * Sp[a][i]
                        if i == a:
                            z = z - vals[u].conjugate()
                        z = z / weight[u]
                        re.append(z.real.mid())
                        im.append(z.imag.mid())
                A.append(re)
                A.append(im)
                bre, bim = [], []
                for j in range(d):
                    z = kn[j] * Sp[a][j]
                    if j == a:
                        z = z - kn[j].conjugate()
                    z = -z
                    bre.append(z.real.mid())
                    bim.append(z.imag.mid())
                B.append(bre)
                B.append(bim)
        Am, Bm = arb_mat(A), arb_mat(B)
        At = Am.transpose()
        try:
            X = (At * Am).solve(At * Bm, algorithm="approx")
        except (ZeroDivisionError, ValueError):
            return None
        out = [None] + [[[None] * d for _ in range(d)] for _ in range(Nc)]
        for i in range(d):
            for n in range(1, Nc + 1):
                u = i * Nc + (n - 1)
                for j in range(d):
                    out[n][i][j] = _arb_to_fraction(X[u, j] / weight[u])
    return out


# --- the fundamental matrix -----------------------------------------------------------------------------------------

@dataclass
class FundamentalMatrix:
    Lam: list
    s: list
    chi: list                       # d x d Fractions
    resonant: dict                  # (n, i, j) -> Fraction
    rule: str
    mult: tuple
    checks: dict
    recognition_error: float
    attempts: int
    seconds: float = 0.0
    failure: str = ""

    @property
    def ok(self):
        return not self.failure

    @property
    def principal(self):
        """Rows with s_j = 0."""
        return [j for j, x in enumerate(self.s) if x == 0]

    def series(self, N):
        return xi_series(self.Lam, self.chi, N, self.resonant)

    def to_json(self):
        return {"Lambda": [str(x) for x in self.Lam], "s": self.s, "chi": [[str(x) for x in r] for r in self.chi],
                "resonant": [[n, i, j, str(v)] for (n, i, j), v in sorted(self.resonant.items())], "rule": self.rule,
                "multiplicities": {"S": list(self.mult[0]), "ST^-1": list(self.mult[1])}, "rh_checks": self.checks,
                "recognition_error": self.recognition_error, "attempts": self.attempts, "failure": self.failure}

    @staticmethod
    def from_json(j, mult=None):
        res = {(n, i, k): Fraction(v) for n, i, k, v in j["resonant"]}
        m = mult or (tuple(j["multiplicities"]["S"]), tuple(j["multiplicities"]["ST^-1"]))
        return FundamentalMatrix([Fraction(x) for x in j["Lambda"]], list(j["s"]),
                                 [[Fraction(x) for x in r] for r in j["chi"]], res, j["rule"], m, dict(j["rh_checks"]),
                                 j["recognition_error"], j["attempts"], 0.0, j.get("failure", ""))


def fundamental_matrix(R, N_cut=24, max_den=10 ** 8, max_candidates=64, max_residual=1e-30):
    t0 = time.perf_counter()
    mult = multiplicities(R)
    cands = lift_candidates(R.Delta, trace_target(mult), max_candidates)
    fm = FundamentalMatrix([], [], [], {}, "", mult, {}, 0.0, 0)
    if not cands:
        fm.failure = "no exponent with the bijective trace"
        return fm
    last = ""
    for Lam, s, rule in cands:
        fm.attempts += 1
        X = solve_numeric(R, Lam, N_cut)
        if X is None:
            last = f"{rule}: the least-squares solve failed"
            continue
        d = R.d
        chi, err = [], 0.0
        for i in range(d):
            row = []
            for j in range(d):
                x = X[1][i][j]
                y = x.limit_denominator(max_den)
                err = max(err, abs(float(x - y)))
                row.append(y)
            chi.append(row)
        checks = rh_checks(Lam, chi, mult)
        if not all(checks.values()):
            last = f"{rule}: the recognised chi fails the exact RH equations (recognition error {err:.1e})"
            continue
        res = {(n, i, j): X[n][i][j].limit_denominator(max_den)
               for n in range(2, N_cut + 1) for i in range(d) for j in range(d) if n + Lam[i] - Lam[j] == 0}
        try:
            xi_series(Lam, chi, N_cut, res)
        except XiError as e:
            last = f"{rule}: {e}"
            continue
        fm.Lam, fm.s, fm.chi, fm.resonant, fm.rule, fm.checks, fm.recognition_error = Lam, s, chi, res, rule, checks, err
        # the Riemann-Hilbert equations fix the representation of Xi only up to conjugation (the entries of chi at a
        # resonance 1 + Lambda_i - Lambda_j = 0 do not enter them): the S relation itself decides
        r = residual(R, fm, N=40, prec=192, points=4)
        if not r < max_residual:
            last = f"{rule}: the S relation fails on the arc (residual {r:.1e})"
            fm.Lam, fm.s, fm.chi, fm.resonant, fm.rule, fm.checks = [], [], [], {}, "", {}
            continue
        fm.seconds = time.perf_counter() - t0
        return fm
    fm.failure = f"no candidate exponent passed ({fm.attempts} tried); last: {last}"
    fm.seconds = time.perf_counter() - t0
    return fm


def residual(R, fm, N=60, prec=256, points=8):
    """max over points of the arc tau = exp(i theta), theta in (pi/3, 2 pi/3), of |conj Xi(tau) - S' Xi(tau)| relative to
    |S' Xi(tau)| (an upper bound for the partial sums through q^N; the tail is not bounded)."""
    d = R.d
    X = fm.series(N)
    worst = arb(0)
    with ctx.workprec(prec):
        pi = arb.pi()
        lam = [arb(_q(x)) for x in fm.Lam]
        Sp = [[acb(R.Sp[i, j]) for j in range(d)] for i in range(d)]
        for k in range(points):
            th = pi / 3 + (pi / 3) * arb(2 * k + 1) / (2 * points)
            tau = acb(th.cos(), th.sin())
            q = acb(2 * tau).exp_pi_i()
            M = [[acb(0)] * d for _ in range(d)]
            qp = acb(1)
            for n in range(N + 1):
                Xn = X[n]
                for i in range(d):
                    for j in range(d):
                        v = Xn[i, j]
                        if v != 0:
                            M[i][j] += acb(arb(v)) * qp
                qp *= q
            lf = [acb(2 * tau * L).exp_pi_i() for L in lam]
            Z = [[lf[i] * M[i][j] for j in range(d)] for i in range(d)]
            SZ = [[sum((Sp[i][l] * Z[l][j] for l in range(d)), acb(0)) for j in range(d)] for i in range(d)]
            num = max(abs(Z[i][j].conjugate() - SZ[i][j]).upper() for i in range(d) for j in range(d))
            den = max(abs(SZ[i][j]).upper() for i in range(d) for j in range(d))
            worst = max(worst, num / den)
    return float(worst.upper())


# --- the character space ---------------------------------------------------------------------------------------------

class EmptySpace(Exception):
    pass


class CharacterSpace:
    """The character vectors Z = Xi P of a datum at its central charge, in the coordinates a = the principal coefficients
    a_{t,0} (rows t != 0 with Delta_t <= 0, in row order): P = M a + p0 and C a + c0 = 0 (exact; EmptySpace when the
    conditions have no solution)."""

    def __init__(self, R, fm, depth=30):
        self.R, self.fm = R, fm
        d, s = R.d, fm.s
        self.coords = [t for t in range(1, d) if R.Delta[t] <= 0]
        self.depth = depth
        self.Xi = fm.series(max(s) + depth + 1)
        free = [j for j in range(d) if s[j] == 0]           # unknowns u = (P_j : s_j = 0)
        self.free = free
        X = self.Xi

        def row_of(n, j):                                   # (Xi[n] P)_j as a row over u
            return [_F(X[n][j, k]) for k in free]
        E, e = [], []
        for j in range(d):
            for n in range(1, s[j]):
                E.append(row_of(n, j))
                e.append(Fraction(0))
        E.append(row_of(s[0], 0))                           # a_00 = 1
        e.append(Fraction(1))
        A = [row_of(s[t], t) for t in self.coords]          # a = A u
        u0, Nb = _affine_solution(E, e, len(free))
        if u0 is None:
            raise EmptySpace(f"{R.atlas_id}: the vanishing conditions have no solution")
        AN = _matmul(A, Nb)                                  # a = A u0 + AN z
        k = len(Nb[0]) if Nb and Nb[0] else 0
        if k and _rank(AN) < k:
            raise ValueError(f"{R.atlas_id}: the principal part does not determine P (the exponent is not bijective)")
        Au0 = [sum(A[t][i] * u0[i] for i in range(len(free))) for t in range(len(self.coords))]
        # z = Lz (a - Au0) with a left inverse of AN; the rest of a - Au0 must vanish: C a + c0 = 0
        Lz, Cm = _left_inverse_and_cokernel(AN, len(self.coords), k)
        self.C = Cm
        self.c0 = [-sum(row[t] * Au0[t] for t in range(len(self.coords))) for row in Cm]
        # u = u0 + Nb Lz (a - Au0)  ->  P = M a + p0
        NL = _matmul(Nb, Lz) if k else [[Fraction(0)] * len(self.coords) for _ in free]
        Mu = NL
        pu = [u0[i] - sum(NL[i][t] * Au0[t] for t in range(len(self.coords))) for i in range(len(free))]
        self.M = [[Fraction(0)] * len(self.coords) for _ in range(d)]
        self.p0 = [Fraction(0)] * d
        for idx, j in enumerate(free):
            self.M[j] = list(Mu[idx])
            self.p0[j] = pu[idx]

    def P(self, a):
        d = self.R.d
        return [sum((self.M[j][t] * a[t] for t in range(len(a))), Fraction(0)) + self.p0[j] for j in range(d)]

    def satisfies_constraints(self, a):
        return all(sum((row[t] * a[t] for t in range(len(a))), Fraction(0)) + c == 0 for row, c in zip(self.C, self.c0))

    def rows(self, a, depth=None):
        """a_{j,n}, n = 0..depth: the coefficient of q^{Delta_j + n} in row j of Z = Xi P(a) (Fractions)."""
        depth = self.depth if depth is None else depth
        P = self.P(a)
        s, X = self.fm.s, self.Xi
        Pq = [_q(x) for x in P]
        out = []
        for j in range(self.R.d):
            row = []
            for n in range(depth + 1):
                Xn = X[s[j] + n]
                row.append(_F(sum((Xn[j, k] * Pq[k] for k in range(self.R.d) if P[k] != 0), fmpq(0))))
            out.append(row)
        return out


def euler_phi(N):
    """prod_{n>=1} (1 - q^n) through q^N: sum over k in Z of (-1)^k q^{k(3k-1)/2} (Euler's pentagonal number theorem)."""
    out = [0] * (N + 1)
    out[0] = 1
    k = 1
    while k * (3 * k - 1) // 2 <= N:
        for g in (k * (3 * k - 1) // 2, k * (3 * k + 1) // 2):
            if g <= N:
                out[g] += (-1) ** k
        k += 1
    return out


def virasoro(rows):
    """Virasoro multiplicities of each row for c > 1: m_k = [q^k] (row times prod_n (1 - q^n)); in the vacuum row (the first)
    m_1 is raised by 1, because the vacuum module of the Virasoro algebra has character (1 - q) / prod_n (1 - q^n)."""
    out = []
    for j, r in enumerate(rows):
        N = len(r) - 1
        m = _mul(list(r), euler_phi(N), N)
        if j == 0 and N >= 1:
            m[1] += 1
        out.append(m)
    return out


# --- small exact linear algebra over Fractions ----------------------------------------------------------------------

def _matmul(A, B):
    if not A or not B:
        return [[] for _ in A]
    n, m, k = len(A), len(B), len(B[0])
    return [[sum((A[i][l] * B[l][j] for l in range(m)), Fraction(0)) for j in range(k)] for i in range(n)]


def _rref(rows, ncols):
    M = [list(r) for r in rows]
    piv, r = [], 0
    for c in range(ncols):
        p = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        inv = 1 / M[r][c]
        M[r] = [x * inv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    return M[:r], piv


def _rank(A):
    if not A or not A[0]:
        return 0
    return len(_rref(A, len(A[0]))[1])


def _affine_solution(E, e, n):
    """(u0, Nb): every solution of E u = e is u0 + Nb z (Nb an n x k basis of the kernel); (None, None) if none."""
    aug = [list(r) + [v] for r, v in zip(E, e)]
    R_, piv = _rref(aug, n + 1)
    if n in piv:
        return None, None
    u0 = [Fraction(0)] * n
    for row, c in zip(R_, piv):
        u0[c] = row[n]
    freec = [c for c in range(n) if c not in piv]
    Nb = [[Fraction(0)] * len(freec) for _ in range(n)]
    for t, fc in enumerate(freec):
        Nb[fc][t] = Fraction(1)
        for row, c in zip(R_, piv):
            Nb[c][t] = -row[fc]
    return u0, Nb


def _left_inverse_and_cokernel(AN, m, k):
    """For an m x k matrix AN of rank k: (Lz, C) with Lz AN = I_k (k x m) and C (rows) a basis of the left kernel of AN
    (C AN = 0), so that v is in the image of AN iff C v = 0, and then v = AN Lz v."""
    # rref of [AN | I_m]: rows with zero AN part give the cokernel; the pivot rows give a left inverse
    aug = [list(AN[i]) + [Fraction(int(i == j)) for j in range(m)] for i in range(m)] if k else \
        [[Fraction(int(i == j)) for j in range(m)] for i in range(m)]
    width = (k + m) if k else m
    R_, piv = _rref(aug, width)
    if not k:
        return [], [list(r) for r in R_]
    Lz = [[Fraction(0)] * m for _ in range(k)]
    C = []
    for row, c in zip(R_, piv):
        if c < k:
            Lz[c] = row[k:]
        else:
            C.append(row[k:])
    return Lz, C

