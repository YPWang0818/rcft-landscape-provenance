"""Exact q-series used by the tests on the weight-one currents (lists of integers or Fractions, index = power of q)."""
from fractions import Fraction
from functools import lru_cache


def eisenstein2(n):
    """E_2 = 1 - 24 sum_{m>=1} sigma_1(m) q^m, the first n coefficients."""
    return [1] + [-24 * sum(d for d in range(1, m + 1) if m % d == 0) for m in range(1, n)]


def eisenstein4(n):
    """E_4 = 1 + 240 sum_{m>=1} sigma_3(m) q^m, the first n coefficients."""
    return [1] + [240 * sum(d ** 3 for d in range(1, m + 1) if m % d == 0) for m in range(1, n)]


def times(series, rows, n):
    """The product of the q-series `series` with every row, n coefficients each (exact)."""
    return [[sum(series[j] * r[i - j] for j in range(i + 1)) for i in range(min(n, len(r)))] for r in rows]


def e2_times(rows, n):
    """E_2 times every row, n coefficients each."""
    return times(eisenstein2(n), rows, n)


def serre(rows, exponents, weight, n):
    """The Serre derivative D_w = q d/dq - (w/12) E_2 of the vector whose row r is q^(exponents[r]) sum_n rows[r][n] q^n;
    it maps forms of weight w to forms of weight w + 2 with the same exponents."""
    e2 = eisenstein2(n)
    return [[(Fraction(exponents[r]) + i) * row[i] - Fraction(weight, 12) * sum(e2[j] * row[i - j] for j in range(i + 1))
             for i in range(min(n, len(row)))] for r, row in enumerate(rows)]


def partitions(n_max, min_part=1):
    """The number of partitions of 0, ..., n_max into parts >= min_part: the coefficients of 1/prod_{m >= min_part}(1 - q^m)
    (min_part = 2: the vacuum Verma module of the Virasoro algebra modulo L_{-1}|0>)."""
    p = [0] * (n_max + 1)
    p[0] = 1
    for m in range(min_part, n_max + 1):
        for n in range(m, n_max + 1):
            p[n] += p[n - m]
    return p


def mul(a, b, N):
    """The product of two series through q^N."""
    out = [0] * (N + 1)
    for i, x in enumerate(a[:N + 1]):
        if x:
            for j, y in enumerate(b[:N + 1 - i]):
                if y:
                    out[i + j] += x * y
    return out


def inv_phi_power(r, N):
    """prod_{m>=1} (1 - q^m)^(-r) through q^N: the character of a Fock module of r free bosons."""
    out = [1] + [0] * N
    p = partitions(N)
    for _ in range(r):
        out = mul(out, p, N)
    return out


def shifted(series, offset, N):
    """q^offset times the series, through q^N."""
    return ([0] * offset + list(series))[:N + 1] + [0] * max(0, N + 1 - offset - len(series))


def minimal_series_index(c_prime):
    """m >= 3 with c' = 1 - 6/(m(m+1)), the central charge of the unitary minimal model M(m+1, m); None when c' is not such
    a value.  (Friedan-Qiu-Shenker: a unitary representation of the Virasoro algebra with 0 < c < 1 has such a c.)"""
    c_prime = Fraction(c_prime)
    if not 0 < c_prime < 1:
        return None
    x = 6 / (1 - c_prime)                                   # m (m + 1)
    m = int(round(float(x) ** 0.5))
    for mm in (m - 1, m, m + 1):
        if mm >= 3 and mm * (mm + 1) == x:
            return mm
    return None


def minimal_weight(m, r, s):
    """h_{r,s} = ((r (m+1) - s m)^2 - 1) / (4 m (m+1)) of the unitary minimal model M(m+1, m), 1 <= r < m, 1 <= s <= m."""
    return Fraction((r * (m + 1) - s * m) ** 2 - 1, 4 * m * (m + 1))


@lru_cache(maxsize=None)
def minimal_characters(m, N):
    """((h, coefficients a_0..a_N), ...) of the irreducible modules of the unitary minimal model M(m+1, m), one per class
    (r, s) ~ (m - r, m + 1 - s), sorted by h.  Rocha-Caridi with p = m + 1, q = m:
        chi_{r,s} = q^(h - c/24) / prod(1 - q^n) * sum_{k in Z} ( q^(k (p q k + p r - q s)) - q^((p k + s)(q k + r)) )."""
    p, q = m + 1, m
    inv_phi = partitions(N)
    out = {}
    for r in range(1, q):
        for s in range(1, p):
            h = minimal_weight(m, r, s)
            if h in out:
                continue
            num = [0] * (N + 1)
            k = 0
            while True:
                hit = False
                for kk in {k, -k}:
                    for e, sign in ((kk * (p * q * kk + p * r - q * s), 1), ((p * kk + s) * (q * kk + r), -1)):
                        if 0 <= e <= N:
                            num[e] += sign
                            hit = True
                if not hit and k > 0 and k * (p * q * k - p * r - q * s) > N:
                    break
                k += 1
            out[h] = tuple(sum(num[j] * inv_phi[n - j] for j in range(n + 1)) for n in range(N + 1))
    return tuple(sorted(out.items()))
