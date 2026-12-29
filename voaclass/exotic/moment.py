"""
The moment certificate (Proposition "moment certificate" of Part III), in ball arithmetic.

Setting: U conformal in V = V_Lambda with V = U + N, f = ch U - ch N = sum_n f_n q^(n - c/24), f_n = 2 dim U_n - dim V_n, and

    f(-1/tau) + sigma f(tau) = 2 Pi(tau),   Pi = sum_{h >= h_min} pi_h q^(h - c/24),  pi_h >= 0.

For a real polynomial psi and Psi(h) = (h - h_min) psi(h)^2 >= 0, written in z = -2 pi (h - c/24) as sum_m a_m T_m(z) (Touchard
polynomials), and Psi^-(z) = sum_m (-1)^m a_m T_m(z):

    sum_n f_n w_n(sigma) = 2 alpha(Pi) >= 0,   w_n = [Psi^-(z_n) + sigma Psi(z_n)] e^(z_n) / 2,   z_n = -2 pi (n - c/24).

The sum is bounded above with the known dimensions of U (an upper bound where w_n > 0, a lower bound where w_n < 0, both where
the dimension is exact) and |f_n| <= dim V_n beyond, plus an explicit tail beyond N.  A negative upper bound at both ends of an
interval of sigma excludes the interval (the bound is convex in sigma).

    lattice_character_A(r, N)                      dim (V_{A_r})_n, n <= N
    numeric_polynomial(V, known, c, h_min, sigma, degree, N)    a polynomial psi (floating point; it only has to work)
    certificate(V, known, c, h_min, sigma2_list, psi, upper, lower, N, rank, prec, gram=None)  -> per sigma^2 the upper bound (a ball);
                                                   with `gram`, V = V_L for that lattice and the tail is bounded through it
"""
import math
from fractions import Fraction as F


def theta_A(rank, N):
    """The number of vectors of norm 2m in A_rank (inside Z^(rank+1), coordinates summing to 0), m <= N."""
    cur = {(0, 0): 1}
    B = int((2 * N) ** 0.5) + 1
    for _ in range(rank + 1):
        new = {}
        for (s, nr), c in cur.items():
            for x in range(-B, B + 1):
                n2 = nr + x * x
                if n2 <= 2 * N:
                    new[(s + x, n2)] = new.get((s + x, n2), 0) + c
        cur = new
    return [cur.get((0, 2 * m), 0) for m in range(N + 1)]


def lattice_character_A(rank, N):
    """dim (V_{A_rank})_n for n <= N: theta series times the partition function of rank colours."""
    th = theta_A(rank, N)
    p = [1] + [0] * N
    for _ in range(rank):
        for k in range(1, N + 1):
            for n in range(k, N + 1):
                p[n] += p[n - k]
    out = [0] * (N + 1)
    for i, x in enumerate(th):
        if x:
            for j in range(N + 1 - i):
                out[i + j] += x * p[j]
    return out


def _stirling2(n, k):
    from sympy.functions.combinatorial.numbers import stirling
    return int(stirling(n, k, kind=2))


def _stirling1(n, k):
    from sympy.functions.combinatorial.numbers import stirling
    return int(stirling(n, k, kind=1, signed=True))


def numeric_polynomial(V, known, c, hmin, sigma, deg, N):
    """psi as coefficients in h (floating point, normalized): the minimal eigenvector of the localized Hankel matrix of the
    worst-case sequence f_n (the known dimensions, -dim V_n beyond)."""
    import mpmath as mp
    mp.mp.dps = 120
    c24 = mp.mpf(F(c).numerator) / F(c).denominator / 24
    hmin = mp.mpf(F(hmin).numerator) / F(hmin).denominator
    R = 2 * deg + 1
    St2 = [[_stirling2(m, k) for k in range(R + 1)] for m in range(R + 1)]
    St1 = [[_stirling1(r, m) for m in range(R + 1)] for r in range(R + 1)]
    zmax = 2 * mp.pi * (c24 - hmin)
    zs = [-2 * mp.pi * (n - c24) for n in range(N + 1)]
    f = [2 * known[n] - V[n] for n in range(len(known))] + [-V[n] for n in range(len(known), N + 1)]
    Fm = [sum(fn * sum(St2[m][k] * z ** k for k in range(m + 1)) * mp.e ** z for fn, z in zip(f, zs)) for m in range(R + 1)]
    cc = [(sigma + (-1) ** m) * Fm[m] / 2 for m in range(R + 1)]
    mom = [sum(St1[r][m] * cc[m] for m in range(r + 1)) for r in range(R + 1)]
    H = mp.matrix(deg + 1, deg + 1)
    for i in range(deg + 1):
        for j in range(deg + 1):
            H[i, j] = zmax * mom[i + j] - mom[i + j + 1]
    E, Q = mp.eigsy(H)
    i0 = min(range(deg + 1), key=lambda i: E[i])
    pz = [Q[i, i0] for i in range(deg + 1)]
    ph = [mp.mpf(0)] * (deg + 1)
    for i, a in enumerate(pz):
        for k in range(i + 1):
            ph[k] += a * (-2 * mp.pi) ** i * mp.binomial(i, k) * (-c24) ** (i - k)
    top = max(abs(x) for x in ph)
    return [F(int(mp.nint(x / top * 10 ** 12)), 10 ** 12) for x in ph]


def _lambda_min_lower(gram):
    """A positive rational l = 2^-j with G - l I positive definite (leading principal minors, exactly)."""
    import flint
    r = len(gram)
    lam = F(1)
    while lam > F(1, 2 ** 40):
        M = [[F(gram[i][j]) - (lam if i == j else 0) for j in range(r)] for i in range(r)]
        if all(flint.fmpq_mat(k, k, [flint.fmpq(M[i][j].numerator, M[i][j].denominator) for i in range(k) for j in range(k)]).det() > 0
               for k in range(1, r + 1)):
            return lam
        lam /= 2
    raise ValueError("the Gram matrix is not positive definite")


def certificate(V, known, c, hmin, sigma2, psi, upper=None, lower=None, N=60, rank=None, prec=400, gram=None):
    """The upper bound for sum_n f_n w_n(sigma) at sigma = sqrt(s2), s2 in sigma2 (balls), for the ambient V_{A_rank}.

    V: dim V_n for n <= N; known: dim U_n for n < len(known); upper / lower: the weights at which known[n] is an upper /
    lower bound (both: exact); psi: rational coefficients in h; c = rank (the central charge of V_{A_rank})."""
    from flint import arb, ctx, fmpq
    rank = int(c) if rank is None else rank
    upper = set(range(len(known))) if upper is None else set(upper)
    lower = set(range(len(known))) if lower is None else set(lower)
    old = ctx.prec
    ctx.prec = prec
    try:
        c24 = F(c) / 24
        hmin = F(hmin)
        q = lambda x: arb(fmpq(F(x).numerator, F(x).denominator))           # noqa: E731
        p = [F(x) for x in psi]
        deg = len(p) - 1
        p2 = [F(0)] * (2 * deg + 1)
        for i, x in enumerate(p):
            for j, y in enumerate(p):
                p2[i + j] += x * y
        W = [F(0)] * (2 * deg + 2)                                          # Psi(h) = (h - hmin) psi(h)^2
        for i, x in enumerate(p2):
            W[i + 1] += x
            W[i] -= hmin * x
        R = 2 * deg + 1
        pi = arb.pi()
        wz = [arb(0)] * (R + 1)                                             # Psi in z: h = c/24 - z / (2 pi)
        for r, cf in enumerate(W):
            if cf == 0:
                continue
            for k in range(r + 1):
                wz[k] += q(cf) * arb(math.comb(r, k)) * q(c24) ** (r - k) * (arb(-1) / (2 * pi)) ** k
        St2 = [[_stirling2(m, k) for k in range(R + 1)] for m in range(R + 1)]
        St1 = [[_stirling1(r, m) for m in range(R + 1)] for r in range(R + 1)]
        am = [sum((wz[r] * St1[r][m] for r in range(m, R + 1)), arb(0)) for m in range(R + 1)]      # Psi = sum a_m T_m
        wm = [sum((am[m] * ((-1) ** m) * St2[m][k] for m in range(k, R + 1)), arb(0)) for k in range(R + 1)]

        def poly(cf, z):
            out = arb(0)
            for c_ in reversed(cf):
                out = out * z + c_
            return out
        zs = [-2 * pi * q(F(n) - c24) for n in range(N + 1)]
        Wp = [poly(wz, z) * z.exp() for z in zs]
        Wm = [poly(wm, z) * z.exp() for z in zs]
        for n in (0, 1, 5):                                                 # the two expansions of Psi agree
            direct = q((F(n) - hmin) * sum(c_ * F(n) ** i for i, c_ in enumerate(p)) ** 2) * zs[n].exp()
            if not (Wp[n] - direct).contains(0):
                raise ArithmeticError("the expansion of Psi in z is wrong")
        # tail beyond N: dim V_n <= Gm e^(pi n) with Gm >= sum_m dim V_m e^(-pi m) (A_rank inside Z^(rank+1));
        # |Psi(z)|, |Psi^-(z)| <= Cw |z|^R for |z| >= 1
        if gram is None:
            th3 = sum(((-pi * k * k / 2).exp() for k in range(1, 40)), arb(0)) * 2 + 1 + arb(2) * (-pi * 800).exp()
            Gm = th3 ** (rank + 1)
        else:
            # V = V_L for the lattice with this Gram matrix: |v|^2 >= l |x|^2 for the coordinates x of v (G - l I positive
            # definite, checked exactly), so theta_L(e^-pi) <= theta_Z(e^(-pi l))^rank
            rank = len(gram)
            l_ = _lambda_min_lower(gram)
            ql = q(l_)
            a_, K_ = pi * ql / 2, 4000                                     # sum_{k >= K} e^(-a k^2) <= e^(-a K^2) / (1 - e^(-2 a K))
            thz = sum(((-a_ * k * k).exp() for k in range(1, K_)), arb(0)) * 2 + 1 \
                + 2 * (-a_ * K_ * K_).exp() / (1 - (-2 * a_ * K_).exp())
            Gm = thz ** rank
        for m in range(1, 200):
            Gm = Gm / (1 - (-pi * m).exp()) ** rank
        Gm = Gm * arb("1.0001")
        Cw = sum((abs(x) for x in wz), arb(0)) + sum((abs(x) for x in wm), arb(0))
        tail = arb(0)
        for n in range(N + 1, N + 400):
            tail += (2 * pi * n) ** R * (-pi * n).exp()
        tail = tail * arb("1.01") * Gm * Cw * (pi * 2 * q(c24)).exp()
        out = []
        for s2 in sigma2:
            sig = q(s2).sqrt()
            total = arb(0)
            use = []
            for n in range(N + 1):
                w = (Wm[n] + sig * Wp[n]) / 2
                if n < len(known) and n in upper and n in lower:
                    total += (2 * known[n] - V[n]) * w
                    use.append("=")
                elif n < len(known) and w < 0 and n in lower:
                    total += (2 * known[n] - V[n]) * w
                    use.append("-")
                elif n < len(known) and w > 0 and n in upper:
                    total += (2 * known[n] - V[n]) * w
                    use.append("+")
                else:
                    total += V[n] * abs(w)
                    use.append("|")
            bound = total + tail
            out.append({"sigma2": str(F(s2)), "upper_bound": bound.str(12), "negative": bool(bound < 0),
                        "use": "".join(use[:len(known) + 2]), "tail": tail.str(5)})
        return out
    finally:
        ctx.prec = old
