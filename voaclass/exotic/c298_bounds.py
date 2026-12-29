"""
No. 298: the bounds on the modules -- the moment bound on d_A = dim_C V_{A6}, the bound on the lowest weights, the finite check of
the lowest weights of a second summand of V_{A6 + omega_1}, the near-group arithmetic -- and the checks of the records they use.

    dA_bound(W_in_s, known, N=60, prec=400)  the inequality 0 <= sum_n (dim U_n - dim (V_{A6})_n / d_A) W^-(z_n) e^{z_n} + tail,
                                             linear in x = 1/d_A: (A, B) with the left side <= A + x B; with A < 0 < B it fails for
                                             x < -A / B, i.e. for d_A > B / (-A) (ball arithmetic)
    hbound(dA_max)                           r <= 7 d_A^2 simple modules; lowest weights <= r'(r' - 1)/12 + r'/4
    finite_check(rec)                        for every top type and 1 <= n <= n_max: some prime has E_{p,t}(3/7 + n) != 0 mod p
    near_group(dA_max)                       d_A = 2 + k xi for the near-group integer k: k = 1 is the only value <= dA_max
"""
import math
from fractions import Fraction as F

DIM_U0 = [1, 2, 12, 39, 138, 418, 1236]      # dim U_n[0], n <= 6 (exact: Steps 3 and 5 of Section ex298-strong)

KNOWN = [1, 14, 120, 519, 2130, 7318, 23412]      # dim U_n exactly for n <= 5, a lower bound for n = 6


def dA_bound(W_in_s, known=KNOWN, exact_upto=5, N=60, prec=400):
    """The moment functional of W (a polynomial in s = 1/4 - h, W >= 0 for h >= 1/11) applied to
        ch_U(-1/tau) - x ch_A(-1/tau) = (1/(sqrt7 d_A)) sum_{Y != U} (d_Y - m_Y) ch_Y(tau),   x = 1/d_A:
    the right side gives a number >= 0; the left side is sum_n (u_n - x V_n) W^-(z_n) e^{z_n}, z_n = -2 pi (n - 1/4),
    W^- = sum_m (-1)^m a_m T_m (Touchard polynomials) for W(z) = sum_m a_m T_m(z).  u_n = dim U_n: exact for n <= exact_upto
    (only n = 0, 1 enter where the coefficient is positive), the lower bound `known` for n <= 6 where the coefficient is negative,
    0 <= u_n <= V_n otherwise, and an explicit tail for n > N.  Returns the balls A, B with left side <= A + x B, the signs of
    the coefficients and the resulting bound on d_A."""
    from flint import arb, ctx, fmpq
    from sympy.functions.combinatorial.numbers import stirling
    from . import moment
    old = ctx.prec
    ctx.prec = prec
    try:
        V = moment.lattice_character_A(6, N)
        Ws = [F(x) for x in W_in_s]
        Rr = len(Ws) - 1
        St1 = [[int(stirling(r, m, kind=1, signed=True)) for m in range(Rr + 2)] for r in range(Rr + 2)]
        St2 = [[int(stirling(m, k, kind=2)) for k in range(Rr + 2)] for m in range(Rr + 2)]
        pi = arb.pi()

        def q(t):
            return arb(fmpq(t.numerator, t.denominator))
        wz = [q(Ws[r]) / (2 * pi) ** r for r in range(Rr + 1)]           # W(z) = sum Ws[r] (z / 2 pi)^r
        am = [sum((wz[r] * St1[r][m] for r in range(m, Rr + 1)), arb(0)) for m in range(Rr + 1)]
        wm = [sum((am[m] * ((-1) ** m) * St2[m][k] for m in range(k, Rr + 1)), arb(0)) for k in range(Rr + 1)]

        def poly(cf, z):
            out = arb(0)
            for c_ in reversed(cf):
                out = out * z + c_
            return out
        c24 = F(1, 4)
        zs = [-2 * pi * q(F(n) - c24) for n in range(N + 1)]
        Wm = [poly(wm, z) * z.exp() for z in zs]
        # tail n > N: |u_n - x V_n| <= V_n <= e^{pi n} G (the theta function of A6 times the partition function, bounded at q = e^-pi)
        th3 = sum(((-pi * k * k / 2).exp() for k in range(1, 40)), arb(0)) * 2 + 1 + arb(2) * (-pi * 800).exp()
        G = th3 ** 7
        for m in range(1, 200):
            G = G / (1 - (-pi * m).exp()) ** 6
        G = G * arb("1.0001")
        Cw = sum((abs(t) for t in wm), arb(0))
        tail = arb(0)
        for n in range(N + 1, N + 400):
            tail += (2 * pi * n) ** Rr * (-pi * n).exp()
        tail = tail * arb("1.01") * G * Cw * (pi / 2).exp()
        A = arb(0)
        signs = []
        for n in range(N + 1):
            neg, pos = Wm[n] < 0, Wm[n] > 0
            signs.append(-1 if neg else (1 if pos else 0))
            if n < 2:
                A += known[n] * Wm[n]                              # dim U_0 = 1, dim U_1 = 14 exactly
            elif n < len(known):
                A += known[n] * Wm[n] if neg else V[n] * abs(Wm[n])     # lower bounds where the coefficient is negative
            else:
                A += V[n] * Wm[n] if pos else (arb(0) if neg else V[n] * abs(Wm[n]))
        A += tail
        B = -sum((V[n] * Wm[n] for n in range(N + 1)), arb(0))
        ok_sign = A < 0 and B > 0                 # 0 <= A + x B forces x >= -A / B, i.e. d_A <= B / (-A)
        dmax = (B / (-A)) if ok_sign else None
        return {"A": A.str(12), "B": B.str(12), "signs": signs[:12], "negative_2_to_6": all(s == -1 for s in signs[2:7]),
                "negative_2_to_11": all(s == -1 for s in signs[2:12]),
                "dA_max": dmax.str(10) if dmax is not None else None, "dA_max_upper": float(dmax.upper()) if dmax is not None else None,
                "tail": tail.str(5), "N": N, "prec": prec}
    finally:
        ctx.prec = old


def hbound(dA_max):
    """r <= dim C = 7 d_A^2 (every d_Y >= 1); r' <= r; lowest weight <= r'(r' - 1)/12 + r'/4 (modular Wronskian)."""
    r = math.floor(7 * dA_max ** 2 - 1e-12)
    h = F(r * (r - 1), 12) + F(r, 4)
    return {"r_max": r, "h_max": str(h), "h_max_int": math.floor(h), "ok": math.floor(h) <= 46750}


def near_group(dA_max, n=7):
    """d_A = 1 + d_N = 2 + k xi, xi = (n k + sqrt(n^2 k^2 + 4 n)) / 2 (Proposition ex-ng): the values for k = 1, 2."""
    vals = {}
    for k in (1, 2, 3):
        xi = (n * k + math.sqrt(n * n * k * k + 4 * n)) / 2
        vals[k] = 2 + k * xi
    return {"dA_k1": "(11 + sqrt77)/2", "dA_k1_float": round(vals[1], 6), "dA_k2_float": round(vals[2], 4),
            "k_is_1": vals[1] <= dA_max < vals[2] and all(vals[k] > dA_max for k in (2, 3)),
            "global_dimension": ["693/2", "77/2", 77], "global_dimension_check": _gd_check()}


def _gd_check():
    """7 d_A^2 with d_A = (11 + sqrt77)/2: (693 + 77 sqrt77)/2, exactly ((a + b sqrt77)^2 = a^2 + 77 b^2 + 2ab sqrt77)."""
    a, b = F(11, 2), F(1, 2)
    return 7 * (a * a + 77 * b * b) == F(693, 2) and 7 * 2 * a * b == F(77, 2)


def _ev(cf, x, p):
    out = 0
    for c in reversed(cf):
        out = (out * x + c) % p
    return out


def _rat_mod(r, p):
    r = F(r)
    return r.numerator % p * pow(r.denominator % p, -1, p) % p


def check_finite_check(rec):
    """The polynomials: monic, of the stated degree, at primes that split in F and are prime to 7; the known roots of each system are
    roots modulo every prime used for it (a consistency check of the shipped data)."""
    from .field import Field
    from . import modp
    K = Field(-11)
    tops = {s["top_type"] for s in rec["systems"]}
    if tops != {"1", "14", "7", "1+7", "27"}:
        raise AssertionError(f"top types {sorted(tops)}")
    for s in rec["systems"]:
        for P in s["polynomials"]:
            p, cf = P["p"], P["coefficients"]
            if not cf:
                raise AssertionError(f"system {s['top_type']}: no polynomial at {p} (zero eliminant)")
            if not (modp.is_prime(p) and K.split(p) and p % 7 and cf[-1] == 1 and len(cf) - 1 == P["degree"]):
                raise AssertionError(f"system {s['top_type']}: the polynomial at {p}")
            for r in s["known_roots"]:
                if _ev(cf, _rat_mod(r, p), p):
                    raise AssertionError(f"system {s['top_type']}: {r} is not a root modulo {p}")
    # Lemma ex298-transfer: at every prime used, the computed spans of the blocks (n; 0), n <= 6, have the dimensions of U
    # (dim U_n[0] = 1, 2, 12, 39, 138, 418, 1236, exact by Steps 3 and 5), so products are expressed in them exactly
    top = int(rec.get("top", 6))
    # dim_U0_by_prime (every record built since 2026-12-26) is the table checked; the runs of a computed record must agree with it
    runs = {str(k): r["dim_U0"] for k, r in rec.get("runs", {}).items() if "dim_U0" in r}
    by_p = {str(k): v for k, v in rec["dim_U0_by_prime"].items()} if "dim_U0_by_prime" in rec else runs
    for k, v in runs.items():
        if k in by_p and list(by_p[k]) != list(v):
            raise AssertionError(f"dim U[0]_n at {k}: the run {v} disagrees with dim_U0_by_prime {by_p[k]}")
    for p in sorted({P["p"] for s in rec["systems"] for P in s["polynomials"]}):
        dims = by_p.get(str(p))
        if dims is None or list(dims[:top + 1]) != DIM_U0[:top + 1]:
            raise AssertionError(f"dim U[0]_n at {p}: {dims} (want {DIM_U0[:top + 1]})")


def finite_check(rec):
    """Proposition "the finite check": for every top type t and 1 <= n <= n_max, E_{p,t}(3/7 + n) != 0 modulo some prime used for t."""
    n_max = int(rec["n_max"])
    off = F(rec["h_offset"])
    out = {"n_max": n_max, "systems": []}
    for s in rec["systems"]:
        polys = [(P["p"], P["coefficients"]) for P in s["polynomials"]]
        surv = []
        for n in range(1, n_max + 1):
            h = off + n
            if all(_ev(cf, _rat_mod(h, p), p) == 0 for p, cf in polys):
                surv.append(n)
        out["systems"].append({"top_type": s["top_type"], "primes": [p for p, _ in polys], "degrees": [len(c) - 1 for _, c in polys],
                               "survivors": surv})
    out["ok"] = all(not s["survivors"] for s in out["systems"])
    return out


def check_zhu_h0(rec):
    """Proposition ex298-lowest (a): the Cartan quotient at nu = 0 with E = U[0]_{<= 6} (1846-dimensional; I of rank 1824) modulo the ideal
    over p_0 has dimension 3, 1 not in I, and at h = 0 a one-dimensional space of admissible functionals (with chi(1) != 0)."""
    if not (rec["dim_E"] == 1846 and rec["rank_I"] == 1824 and rec["nu0"] == [0, 0] and rec["quotient_dim"] == 3
            and not rec["one_in_ideal"]):
        raise AssertionError("the quotient at nu = 0 is not the one of the paper")
    closed = rec.get("rank_I_closed")                    # computed records: the span closed under * with U[0]_1, U[0]_2 (1828)
    if closed is not None and not rec["rank_I"] <= closed <= rec["dim_E"]:
        raise AssertionError(f"the closed relations have rank {closed}, not between {rec['rank_I']} and {rec['dim_E']}")
    at0 = [r for r in rec["roots"] if int(r["h"]) % int(rec["p"]) == 0]
    if len(at0) != 1 or at0[0]["kernel"] != 1 or not at0[0]["chi_one_nonzero"]:
        raise AssertionError("the nullity at h = 0 is not one")
    out = {"nullity_at_0": 1, "roots": sorted(r["h_rational"] for r in rec["roots"])}
    if closed is not None:
        out["rank_I_closed"] = closed
    return out
