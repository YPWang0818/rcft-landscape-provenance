"""Exact arithmetic in the cyclotomic field Q(zeta_N), zeta_N = exp(2 pi i / N).

An element is an fmpq_poly of degree < phi(N), reduced modulo the N-th cyclotomic polynomial Phi_N and read at zeta_N.
The Anyon Atlas writes S-hat and T as integer combinations of roots of unity, E(a/b) = exp(2 pi i a / b), for example
"-E(2/5) - E(3/5)" or "1 + 2*E(1/12)"; Field.parse reads that notation in any field whose N is a multiple of every
denominator b.  Complex conjugation is zeta -> zeta^-1.  Field.to_acb gives a complex ball.

    F = Field(N)
    x = F.parse("E(1/3) + 2*E(2/3)")
    F.mul(x, F.conj(x)), F.is_real(x), F.to_acb(x, prec)
    conductor(strings) -> the least N for which every E(a/b) in the strings lies in Q(zeta_N)
"""
import functools
import math
import re
from fractions import Fraction

from flint import acb, arb, fmpq, fmpq_poly, fmpz_poly

_TERM = re.compile(r"^\s*([+-]?)\s*(?:(\d+)\s*\*\s*)?(?:E\((\d+)/(\d+)\)|(\d+))\s*$")
_E = re.compile(r"E\((\d+)/(\d+)\)")


def _terms(s):
    """Split an Atlas expression into its terms (sign kept), e.g. '1 - E(1/3)' -> ['1', '-E(1/3)']."""
    s = s.strip()
    out, cur = [], ""
    for i, ch in enumerate(s):
        if ch in "+-" and cur.strip() and not cur.rstrip().endswith("*"):
            out.append(cur)
            cur = ch
        else:
            cur += ch
    out.append(cur)
    return [t for t in (x.strip() for x in out) if t]


def conductor(strings):
    """The least N such that every E(a/b) occurring in the strings is a power of zeta_N (lcm of the reduced b)."""
    n = 1
    for s in strings:
        for a, b in _E.findall(s):
            f = Fraction(int(a), int(b))
            n = math.lcm(n, f.denominator)
    return n


class Field:
    """Q(zeta_N): elements are fmpq_poly reduced modulo Phi_N."""

    def __init__(self, N):
        self.N = int(N)
        self.phi = fmpq_poly(fmpz_poly.cyclotomic(self.N))
        x = fmpq_poly([0, 1])
        p, self._pow = fmpq_poly([1]), []
        for _ in range(self.N):
            self._pow.append(p)
            p = (p * x) % self.phi
        self.zero = fmpq_poly([])
        self.one = fmpq_poly([1])

    # --- construction -------------------------------------------------------------------------------------------
    def root(self, k):
        """zeta_N^k."""
        return self._pow[k % self.N]

    def e(self, q):
        """exp(2 pi i q) for a rational q whose denominator divides N."""
        q = Fraction(q)
        k = q * self.N
        if k.denominator != 1:
            raise ValueError(f"E({q}) is not in Q(zeta_{self.N})")
        return self.root(int(k))

    def rational(self, q):
        q = Fraction(q)
        return fmpq_poly([fmpq(q.numerator, q.denominator)])

    def parse(self, s):
        """An Atlas expression: a sum of terms [-][n*]E(a/b) or [-]n."""
        out = self.zero
        for t in _terms(s):
            m = _TERM.match(t)
            if not m:
                raise ValueError(f"cannot read the term {t!r} of {s!r}")
            sign, coef, a, b, const = m.groups()
            c = int(coef) if coef else 1
            if sign == "-":
                c = -c
            if const is not None:
                out = out + fmpq_poly([c * int(const)])
            else:
                out = out + c * self.e(Fraction(int(a), int(b)))
        return out

    # --- arithmetic ---------------------------------------------------------------------------------------------
    def mul(self, a, b):
        return (a * b) % self.phi

    def conj(self, a):
        """Complex conjugation, zeta -> zeta^-1."""
        out = self.zero
        for k, c in enumerate(a.coeffs()):
            if c != 0:
                out = out + c * self._pow[(-k) % self.N]
        return out

    def is_real(self, a):
        return self.conj(a) == a

    def rational_value(self, a):
        """The rational number a, or None when a is not rational."""
        cs = a.coeffs()
        if len(cs) == 0:
            return Fraction(0)
        if len(cs) == 1:
            c = cs[0]
            return Fraction(int(c.p), int(c.q))
        return None

    def matmul(self, A, B):
        n, m, k = len(A), len(B), len(B[0])
        out = [[self.zero] * k for _ in range(n)]
        for i in range(n):
            for l in range(m):
                a = A[i][l]
                if a == 0:
                    continue
                row = B[l]
                for j in range(k):
                    if row[j] != 0:
                        out[i][j] = out[i][j] + a * row[j]
            out[i] = [x % self.phi for x in out[i]]
        return out

    # --- numerics -----------------------------------------------------------------------------------------------
    @functools.lru_cache(maxsize=None)
    def _zeta(self, prec):
        from flint import ctx
        saved = ctx.prec
        ctx.prec = prec
        try:
            return acb.exp_pi_i(acb(fmpq(2, self.N)))
        finally:
            ctx.prec = saved

    def to_acb(self, a, prec=256):
        """The complex ball of a at zeta_N = exp(2 pi i / N), computed at `prec` bits."""
        from flint import ctx
        saved = ctx.prec
        ctx.prec = prec
        try:
            z = self._zeta(prec)
            out = acb(0)
            for c in reversed(a.coeffs()):
                out = out * z + acb(arb(c))
            return out
        finally:
            ctx.prec = saved
