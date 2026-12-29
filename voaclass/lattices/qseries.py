"""Integer power series for the oscillator parts of the characters (exact Python integers, truncated)."""


def multiply(a, b, n):
    """The first n coefficients of the product of two power series given by their coefficient lists."""
    out = [0] * n
    for i, x in enumerate(a[:n]):
        if x:
            for j, y in enumerate(b[:n - i]):
                if y:
                    out[i + j] += x * y
    return out


def euler_power(e, n, period=1):
    """The first n coefficients of prod_{j >= 1} (1 - q^(period j))^e for an integer e of either sign
    (e = -r, period = 1: the Fock space of r free bosons, q^(r/24) / eta^r)."""
    out = [1] + [0] * (n - 1)
    for j in range(period, n, period):
        for _ in range(abs(e)):
            if e < 0:
                for i in range(j, n):
                    out[i] += out[i - j]
            else:
                for i in range(n - 1, j - 1, -1):
                    out[i] -= out[i - j]
    return out


def plus_power(e, n):
    """The first n coefficients of prod_{j >= 1} (1 + q^j)^e = prod (1 - q^(2j))^e (1 - q^j)^(-e)
    (e = -m: the trace of -1 on the Fock space of m free bosons)."""
    return multiply(euler_power(e, n, 2), euler_power(-e, n), n)


def half_integer_power(r, n, sign):
    """The first 2n coefficients, in powers of x = q^(1/2), of prod_{j >= 1} (1 - sign x^(2j-1))^(-r): the Fock
    space of r free bosons with half-integer modes (sign = +1) and the trace of -1 on it (sign = -1)."""
    m = 2 * n
    out = [1] + [0] * (m - 1)
    for k in range(1, m, 2):
        for _ in range(r):
            for i in range(k, m):
                out[i] += sign * out[i - k]
    return out


def spread(a, k, n):
    """The series a(q^k) with n coefficients: a power series in q read as a series in q^(1/k)."""
    out = [0] * n
    for i, x in enumerate(a):
        if i * k >= n:
            break
        out[i * k] = x
    return out


def leading(series, n_terms):
    """(j, series[j : j + n_terms]) for the first non-zero coefficient j; raises ArithmeticError for the zero series
    or a negative coefficient (the series are graded dimensions)."""
    j = next((i for i, x in enumerate(series) if x), None)
    if j is None:
        raise ArithmeticError("a module with vanishing character")
    if any(x < 0 for x in series):
        raise ArithmeticError("a negative graded dimension")
    return j, list(series[j:j + n_terms])
