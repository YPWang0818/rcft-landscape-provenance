"""
No. 341: the crossing systems with phi_10, assembled exactly over Q from the channel coefficients and the vacuum series (record channels).

    mixed(KT)   <phi| phi(1) tau(z) |tau>:   Q(z) / (1 - z)^10, Q of degree <= 20 symmetric under z -> z/(z-1) (z -> 1 - z on the t side);
                s channel: vacuum series S0 and phi-type primaries of weights 10, 16, 20 (couplings D_x); t channel phi x tau: a tau-type
                primary at every weight 6 + k, k < KT (squared couplings m_w)
    phi(NV)     <phi| phi(1) phi(z) |phi> = P(z) / (1 - z)^20, P symmetric under S_3; vacuum series V_phi, a phi-type primary at every even
                weight 8 .. NV (squared couplings n_x)
    ttp(NV)     <phi| tau(1) tau(z) |tau>:   homogeneous; tau-type primaries at the weights 6 + k where tau x tau has a coupling (D_w)

Each returns the rows of the augmented matrix [A | b] (ttp: A), one per power of z.  voaclass.exotic.c341 (stage "assemble") compares them
entry by entry with the shipped systems, whose solution sets and uniqueness certificates the stage "crossing" recomputes.
"""
from fractions import Fraction as F
from math import comb


def mul(a, b, n=None):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out if n is None else out[:n]


def power(a, n):
    r = [F(1)]
    for _ in range(n):
        r = mul(r, a)
    return r


I2 = [F(1), F(-1), F(1)]
I3 = mul(mul([F(-2), F(1)], [F(-1), F(2)]), [F(1), F(1)])


def geometric(d, n):
    """(1 - z)^(-d) through z^(n - 1)."""
    return [F(comb(d - 1 + k, d - 1)) for k in range(n)]


def coefficients(chan_rec, name, n, key):
    c = [F(x) for x in chan_rec["channels"][name][key][:n]]
    assert len(c) == n and all(c), (name, n)
    return c


def mixed(chan_rec, KT=15, NV=20, xs=(10, 16, 20)):
    import flint
    S0 = [F(x) for x in chan_rec["vacuum"]["S0"][:NV + 1]]
    # the numerators Q of degree <= 20 with (1 - z)^20 Q(z / (z - 1)) = Q(z), spanned by z^a + (-1)^a z^a (1 - z)^(20 - a)
    gens = []
    for a in range(21):
        q = [F(0)] * a + [(-1) ** a * x for x in power([F(1), F(-1)], 20 - a)]
        q[a] += 1
        gens.append(q)
    A = flint.fmpq_mat(21, 21, [flint.fmpq(int(gens[j][i])) for i in range(21) for j in range(21)])
    R, rk = A.rref()
    basis = [gens[next(j for j in range(21) if R[i, j] != 0)] for i in range(rk)]
    s_side = [mul(q, geometric(10, NV + 1), NV + 1) for q in basis]
    t_side = [[sum(q[k] * comb(k, j) * (-1) ** j for k in range(j, 21)) for j in range(KT)] for q in basis]                # Q(1 - u)
    s_cols = [[F(0)] * x + coefficients(chan_rec, f"schan_x{x}_L{NV - x}", NV - x + 1, "K") for x in xs]
    t_cols = []
    for k in range(KT):
        K, col = coefficients(chan_rec, f"tchan_k{k}", KT - k, "K"), [F(0)] * KT
        for l_, c in enumerate(K):
            e = 10 - k - l_                                                   # (1 - u)^e
            for j in range(KT - k - l_):
                col[k + l_ + j] += (-1) ** (l_ + j) * c * (comb(e, j) if e >= 0 else comb(-e + j - 1, j) * (-1) ** j)
        t_cols.append(col)
    rows = [[q[w] for q in s_side] + [-c[w] for c in s_cols] + [F(0)] * KT + [S0[w]] for w in range(NV + 1)]
    rows += [[q[j] for q in t_side] + [F(0)] * len(xs) + [-c[j] for c in t_cols] + [F(0)] for j in range(KT)]
    return rows


def phi(chan_rec, NV=20):
    V = [F(x) for x in chan_rec["vacuum"]["V_phi"][:NV + 1]]
    inv = geometric(20, NV + 1)
    P = [mul(mul(power(I2, 20 - 3 * b), power(I3, 2 * b)), inv, NV + 1) for b in range(7)]
    cols = [[F(0)] * x + coefficients(chan_rec, f"chan_10_10_{x}", NV - x + 1, "A") for x in range(8, NV + 1, 2)]
    return [[q[w] for q in P] + [-c[w] for c in cols] + [V[w]] for w in range(NV + 1)]


def ttp(chan_rec, tau, NV=20):
    """tau: the solution of the functions of tau through weight NV (label -> squared coupling): only its non-zero channels occur."""
    root = [F(1)]                                                             # (1 - z)^(-3/5)
    for j in range(1, NV + 1):
        root.append(root[-1] * (F(3, 5) + j - 1) / j)
    cols = [[F(0)] * (6 + k) + mul(coefficients(chan_rec, f"pchan_k{k}", NV - 5 - k, "K"), root, NV - 5 - k)
            for k in range(0, NV - 5, 2) if F(tau[f"tau{6 + k}"])]
    inv = geometric(6, NV - 5)
    gens = [[F(0)] * 6 + mul(q, inv, NV - 5) for q in (power(I2, 5), mul(power(I2, 2), power(I3, 2)))]
    return [[g[w] for g in gens] + [-c[w] for c in cols] for w in range(6, NV + 1)]


def virasoro_block(h3, n, h=F(3, 5), c=F(7, 10)):
    """The block 1 + ... of <h| phi(1) phi(z) |h> (all weights h) in the channel h3 through z^n, from the null vector of level 3 of L(c, h),
        L_{-3} - 2/(h+2) L_{-1} L_{-2} + 1/((h+1)(h+2)) L_{-1}^3.
    For X of level N, <h|phi(1)phi(z) L_{-k} X> = [ (2 + k - 1) h + N + t - z^{-k} (t + (1 - k) h) ] <h|phi(1)phi(z) X>, t = z d/dz, since
    <h|L_{-k} = 0, [L_m, phi(w)] = w^m (w d/dw + (m+1) h) phi(w) and the degree of homogeneity of <h|phi(w)phi(z)|X> is -2h - N."""
    # the null vector: L_1 and L_2 kill it (Virasoro algebra)
    a, b = F(-2) / (h + 2), 1 / ((h + 1) * (h + 2))
    # L_1: L_{-3} -> 4 L_{-2};  L_{-1}L_{-2} -> (2h+4) L_{-2} + 3 L_{-1}^2;  L_{-1}^3 -> (6h+6) L_{-1}^2
    # L_2: L_{-3} -> 5 L_{-1};  L_{-1}L_{-2} -> (4h + c/2 + 9) L_{-1};        L_{-1}^3 -> (18h+6) L_{-1}
    if (4 + a * (2 * h + 4), 3 * a + b * (6 * h + 6), 5 + a * (4 * h + c / 2 + 9) + b * (18 * h + 6)) != (0, 0, 0):
        raise ArithmeticError("no null vector of this form")

    def low(k, N, f):
        out = {}
        for s, v in f.items():
            out[s] = out.get(s, F(0)) + v * ((1 + k) * h + N + s)
            out[s - k] = out.get(s - k, F(0)) - v * (s + (1 - k) * h)
        return out

    def null(s):
        """The coefficients of z^(s-3), ..., z^s of the null combination on z^s."""
        f = {s: F(1)}
        parts = ((F(1), low(3, 0, f)), (a, low(1, 2, low(2, 0, f))), (b, low(1, 2, low(1, 1, low(1, 0, f)))))
        return [sum(x * g.get(s - 3 + j, F(0)) for x, g in parts) for j in range(4)]
    s0 = h3 - 2 * h
    if null(s0)[0]:
        raise ArithmeticError("the channel is not allowed by fusion")
    A = [F(1)]
    for m in range(1, n + 1):
        A.append(-sum(null(s0 + m - j)[j] * A[m - j] for j in range(1, min(3, m) + 1)) / null(s0 + m)[0])
    return A
