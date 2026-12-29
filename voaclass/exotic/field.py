"""
Multiquadratic number fields K = Q(sqrt D_1, ..., sqrt D_k), the fields of all the constructions of Part III, exactly, and
their reductions at the prime ideals of degree one.

An element is a tuple of 2^k Fractions: the coefficient of prod_{i in S} sqrt(D_i) sits at the index whose binary digits are S
(bit i for sqrt D_i).  For Q(i, sqrt 6) = Field(-1, 6) this is (a, b, c, d) = a + b i + c sqrt6 + d i sqrt6.

    K = Field(-1, 6)
    K.mul(x, y), K.add(x, y), K.conj(x, signs), K.embeddings(x)   (complex values in the 2^k embeddings)
    K.imul(x, y)            the product of integer coordinate tuples (no conversion to Fractions)
    K.split(p)              does p split completely (every D_i a non-zero square modulo p)?
    K.ideals(p)             the 2^k reductions modulo the prime ideals above a split p: tuples r of square roots, r_i^2 = D_i
    K.reduce(x, r, p)       the residue of x (denominators prime to p)
    K.from_residues(vals, p)   the coordinates modulo p from the residues at the 2^k ideals (in the order of ideals(p))
    lift(K, {p: [residues per ideal]})   Chinese remainder over the primes + rational reconstruction (ratrec) of each
                            coordinate: a candidate element of K, to be verified exactly
"""
import itertools
from fractions import Fraction as F


def _sqrt_mod(a, p):
    """A square root of a modulo the odd prime p (Tonelli-Shanks), or None."""
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


class Field:
    def __init__(self, *D):
        self.D = tuple(int(d) for d in D)
        self.k = len(self.D)
        self.n = 1 << self.k
        # sqrt(D_S) sqrt(D_T) = (prod_{i in S cap T} D_i) sqrt(D_{S xor T})
        self._c = [[1] * self.n for _ in range(self.n)]
        for S in range(self.n):
            for T in range(self.n):
                c = 1
                for i in range(self.k):
                    if (S >> i) & 1 and (T >> i) & 1:
                        c *= self.D[i]
                self._c[S][T] = c

    def __repr__(self):
        return "Q(" + ", ".join(f"sqrt({d})" for d in self.D) + ")"

    def zero(self):
        return (F(0),) * self.n

    def one(self):
        return (F(1),) + (F(0),) * (self.n - 1)

    def elem(self, coords):
        return tuple(F(x) for x in coords)

    def add(self, x, y):
        return tuple(a + b for a, b in zip(x, y))

    def sub(self, x, y):
        return tuple(a - b for a, b in zip(x, y))

    def scale(self, x, r):
        r = F(r)
        return tuple(a * r for a in x)

    def mul(self, x, y):
        out = [F(0)] * self.n
        for S, a in enumerate(x):
            if a:
                for T, b in enumerate(y):
                    if b:
                        out[S ^ T] += self._c[S][T] * a * b
        return tuple(out)

    def imul(self, x, y):
        """The product of two elements given by integer (or Fraction) coordinates, without conversion."""
        out = [0] * self.n
        for S, a in enumerate(x):
            if a:
                for T, b in enumerate(y):
                    if b:
                        out[S ^ T] += self._c[S][T] * a * b
        return tuple(out)

    def is_zero(self, x):
        return not any(x)

    def conj(self, x, signs):
        """The automorphism sqrt(D_i) -> signs[i] sqrt(D_i)."""
        out = []
        for S, a in enumerate(x):
            s = 1
            for i in range(self.k):
                if (S >> i) & 1:
                    s *= signs[i]
            out.append(a * s)
        return tuple(out)

    def embeddings(self, x):
        """The values of x in the 2^k complex embeddings (floats)."""
        import cmath
        roots = [cmath.sqrt(d) for d in self.D]
        vals = []
        for signs in itertools.product((1, -1), repeat=self.k):
            v = 0
            for S, a in enumerate(x):
                if a:
                    t = complex(a)
                    for i in range(self.k):
                        if (S >> i) & 1:
                            t *= signs[i] * roots[i]
                    v += t
            vals.append(v)
        return vals

    def split(self, p):
        return all(d % p and pow(d % p, (p - 1) // 2, p) == 1 for d in self.D)

    def ideals(self, p):
        """The reductions at the 2^k prime ideals above a completely split p: tuples (r_1, ..., r_k), r_i^2 = D_i mod p."""
        if not self.split(p):
            raise ValueError(f"{p} does not split completely in {self}")
        base = [_sqrt_mod(d, p) for d in self.D]
        return [tuple(r if s > 0 else (p - r) % p for r, s in zip(base, signs))
                for signs in itertools.product((1, -1), repeat=self.k)]

    def reduce(self, x, r, p):
        v = 0
        for S, a in enumerate(x):
            if a:
                t = a.numerator % p * pow(a.denominator, -1, p) % p
                for i in range(self.k):
                    if (S >> i) & 1:
                        t = t * r[i] % p
                v += t
        return v % p

    def from_residues(self, vals, p):
        """The coordinates modulo p of an element (or an array of elements) from its residues at the 2^k ideals above p, given
        in the order of ideals(p): coordinate S = 2^-k prod_{i in S} r_i^-1 sum_sigma (prod_{i in S} sigma_i) v_sigma."""
        base = self.ideals(p)[0]
        signs = list(itertools.product((1, -1), repeat=self.k))
        inv2k = pow(1 << self.k, -1, p)
        out = []
        for S in range(self.n):
            acc = 0
            for sg, v in zip(signs, vals):
                s = 1
                for i in range(self.k):
                    if (S >> i) & 1:
                        s *= sg[i]
                acc = acc + v * s
            f = inv2k
            for i in range(self.k):
                if (S >> i) & 1:
                    f = f * pow(base[i], -1, p) % p
            out.append(acc * f % p)
        return out


def ratrec(a, m):
    """The rational number r/s with |r|, |s| <= sqrt(m/2) congruent to a modulo m, or None."""
    from math import isqrt
    a %= m
    if a == 0:
        return F(0)
    r0, r1, s0, s1 = m, a, 0, 1
    bound = isqrt(m // 2)
    while r1 > bound:
        q = r0 // r1
        r0, r1, s0, s1 = r1, r0 - q * r1, s1, s0 - q * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return F(r1, s1)


def lift(field, residues):
    """Elements of K from their residues: residues = {p: [array per ideal, in the order of field.ideals(p)]} (numpy object
    arrays of the same shape).  Chinese remainder over the primes, rational reconstruction of each coordinate.  Returns an
    object array of tuples of Fractions (None where the reconstruction fails).  The result must then be verified exactly."""
    import numpy as np
    acc, mod = None, 1
    for p, vals in residues.items():
        co = field.from_residues([np.asarray(v, dtype=object) for v in vals], p)
        if acc is None:
            acc, mod = co, p
        else:
            inv = pow(mod % p, -1, p)
            acc = [x + mod * ((y - x) * inv % p) for x, y in zip(acc, co)]
            mod *= p
    shape = np.asarray(acc[0]).shape
    out = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        v = tuple(ratrec(int(np.asarray(a)[idx]), mod) for a in acc)
        out[idx] = None if any(x is None for x in v) else v
    return out
