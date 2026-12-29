"""Exact algebra for the polynomial systems of the case analyses of Nos. 198, 368 and 369 (voaclass.classify.searches).

Polynomials are dicts {monomial: Fraction} in variables x_0, x_1, ...; a monomial is the sorted tuple of its variable
indices with multiplicity: () the constant, (i,) = x_i, (i, j) = x_i x_j (i <= j), (i, j, k) of degree three, ...  The
systems of the case analyses have degree <= 2 and stay so under the operations below.

Linear propagation (the certificate of emptiness).  The Q-span of the polynomials is brought to reduced echelon form
with the quadratic monomials first; every element of the span of degree <= 1 is then a linear relation l = x_k - a(x)
in the ideal, with a affine and free of x_k, and substituting a for x_k in every polynomial changes neither the ideal
modulo (l) nor the solution set (a solution is determined by its other coordinates).  This is repeated until nothing
changes.  If a non-zero constant lies in the span at some step, 1 is in the ideal and the system has no solution over
any field extension of Q: this is the certificate of emptiness, exact over Q (every step a rational linear
combination or substitution).  If every variable is determined and no polynomial is left, the system has exactly one
solution, rational.  Otherwise the result is "open" with the remaining polynomials.

    propagate(polys, n=None)   -> Result(status "empty" | "point" | "open", rows, subst, rounds)
    decide(polys, n=None, max_degree=4)  propagation, and when it stalls the elements of degree <= 2 of the Macaulay
                               matrices of degree 3, 4 (multiples m p of the remaining polynomials, exact reduced echelon
                               form): they lie in the ideal, join the system, and propagation continues
    substitute_values(polys, values)  set variables to rational values (a gauge case)
    groebner(polys, n)         the reduced Groebner basis over Q in degrevlex (Buchberger with the Gebauer-Moeller
                               criteria; exact: fraction-free over Z with FLINT's reduction, then checked with FLINT's
                               own Buchberger criterion)
    standard_monomials(G, n)   the monomials outside the leading-term ideal of a zero-dimensional Groebner basis
    trace_form_rank(G, n)      the number of distinct complex solutions of a zero-dimensional ideal: the rank of the
                               trace form Tr(m_{b b'}) on Q[x]/I (Stickelberger; exact over Q)
"""
import itertools
import math
from collections import namedtuple
from fractions import Fraction as F

Result = namedtuple("Result", "status rows subst rounds")


# ------------------------------------------------------------------------------------------------ polynomials


def add_constant(p, c):
    q = dict(p)
    q[()] = q.get((), F(0)) + F(c)
    return {m: v for m, v in q.items() if v}


def substitute_values(polys, values):
    """every polynomial with the variables of `values` ({index: rational}) replaced by their values."""
    out = []
    for p in polys:
        q = {}
        for m, c in p.items():
            rest = []
            for i in m:
                if i in values:
                    c = c * values[i]
                else:
                    rest.append(i)
            if c:
                key = tuple(rest)
                q[key] = q.get(key, F(0)) + c
        out.append({m: c for m, c in q.items() if c})
    return out


def substitute(p, k, expr):
    """p with x_k replaced by the affine polynomial expr (degree <= 1)."""
    out = {}
    for m, c in p.items():
        n = m.count(k)
        if not n:
            out[m] = out.get(m, F(0)) + c
            continue
        rest = tuple(i for i in m if i != k)
        terms = [(rest, c)]
        for _ in range(n):
            terms = [(tuple(sorted(r + e)), cc * ce) for r, cc in terms for e, ce in expr.items()]
        for key, v in terms:
            out[key] = out.get(key, F(0)) + v
    return {m: c for m, c in out.items() if c}


def evaluate(p, point):
    """p at a point (a sequence or dict of values)."""
    tot = F(0)
    for m, c in p.items():
        for i in m:
            c = c * point[i]
        tot += c
    return tot


def variables(polys):
    return sorted({i for p in polys for m in p for i in m})


# ------------------------------------------------------------------------------------------------ linear propagation
def _mono_key(m):
    return (-len(m), m)


def rref(polys):
    """The rows of the reduced echelon form of the coefficient matrix of polys (columns: monomials by decreasing degree,
    the constant last), as polynomials (exact over Q, FLINT)."""
    import flint
    monos = sorted({m for p in polys for m in p}, key=_mono_key)
    if not monos:
        return []
    col = {m: j for j, m in enumerate(monos)}
    M = flint.fmpq_mat(len(polys), len(monos))
    for i, p in enumerate(polys):
        for m, c in p.items():
            M[i, col[m]] = flint.fmpq(c.numerator, c.denominator)
    R, rank = M.rref()
    out = []
    for i in range(rank):
        row = {}
        for j in range(len(monos)):
            x = R[i, j]
            if x != 0:
                row[monos[j]] = F(int(x.p), int(x.q))
        out.append(row)
    return out


def propagate(polys, n=None, max_rounds=10000):
    """Exact linear propagation (module docstring).  n: the number of variables (for status "point"; default: the
    variables that occur).  Returns Result(status, rows, subst, rounds): rows the remaining polynomials (reduced echelon
    form), subst {k: affine expression of x_k in the remaining free variables} for every eliminated variable."""
    polys = [p for p in polys if p]
    allv = set(range(n)) if n is not None else set(variables(polys))
    subst = {}
    rows = polys
    for rnd in range(1, max_rounds + 1):
        if any(set(p) == {()} for p in rows):
            return Result("empty", None, subst, rnd)
        if not rows:
            break
        rows = rref(rows)
        if any(set(r) == {()} for r in rows):
            return Result("empty", None, subst, rnd)
        lin = [r for r in rows if all(len(m) <= 1 for m in r)]
        if not lin:
            break
        for r in lin:                       # distinct pivots: each expression is free of the other pivots
            piv = min(m for m in r if len(m) == 1)
            c = r[piv]
            expr = {m: -v / c for m, v in r.items() if m != piv}
            k = piv[0]
            rows = [substitute(p, k, expr) for p in rows]
            for v in list(subst):
                if k in {i for m in subst[v] for i in m}:
                    subst[v] = substitute(subst[v], k, expr)
            subst[k] = expr
        rows = [p for p in rows if p]
    else:
        raise RuntimeError("linear propagation did not terminate")
    if not rows and allv <= set(subst) and all(set(e) <= {()} for e in subst.values()):
        return Result("point", [], subst, rnd)
    return Result("open", rows, subst, rnd)


def _times(p, m):
    """p times the monomial m."""
    return {tuple(sorted(k + m)): c for k, c in p.items()}


def low_degree_part(polys, degree, keep=2):
    """The elements of degree <= keep in the Q-span of {m p : p in polys, m a monomial, deg(m p) <= degree} (the
    Macaulay matrix of that degree in reduced echelon form, monomials by decreasing degree): elements of the ideal."""
    vs = variables(polys)
    rows = []
    for p in polys:
        dp = max(len(m) for m in p)
        for k in range(degree - dp + 1):
            for m in itertools.combinations_with_replacement(vs, k):
                rows.append(_times(p, m))
    return [r for r in rref(rows) if max(len(m) for m in r) <= keep]


def decide(polys, n=None, max_degree=4, max_columns=2500, groebner_fallback=True):
    """propagate, and when it stalls, the Macaulay matrices of degree 3, ..., max_degree: their elements of degree <= 2
    join the system (they lie in the ideal), and propagation continues.  Result as for propagate (status "open" when
    neither finds 1 nor determines a point), with rounds = the largest Macaulay degree used (2: propagation alone).  A
    Macaulay matrix with more than max_columns monomials is not built.  Last (groebner_fallback): if the remaining
    system has 1 in its ideal modulo 2^31 - 1, its exact Groebner basis over Q is computed (rounds = "groebner" when it
    is {1}); otherwise the result stays open."""
    res = propagate(polys, n)
    used = 2
    while res.status == "open" and res.rows:
        grown = False
        nv = len(variables(res.rows))
        for D in range(3, max_degree + 1):
            if math.comb(nv + D, D) > max_columns:
                break
            low = low_degree_part(res.rows, D)
            if len(low) > len(res.rows) or any(set(r) == {()} for r in low):
                used = max(used, D)
                sub = res.subst
                nxt = propagate(low, None)
                # compose the substitutions: the earlier ones are expressed in the variables nxt may eliminate
                merged = dict(nxt.subst)
                for k, e in sub.items():
                    for v, ev in nxt.subst.items():
                        if v in {i for m in e for i in m}:
                            e = substitute(e, v, ev)
                    merged[k] = e
                allv = set(range(n)) if n is not None else set(merged) | set(variables(nxt.rows or []))
                if nxt.status == "empty":
                    return Result("empty", None, merged, used)
                status = "point" if (not nxt.rows and allv <= set(merged)
                                     and all(set(e) <= {()} for e in merged.values())) else "open"
                res = Result(status, nxt.rows, merged, used)
                grown = True
                break
        if not grown:
            break
    if groebner_fallback and res.status == "open" and res.rows:
        vs = variables(res.rows)
        ren = {v: i for i, v in enumerate(vs)}
        rows = [{tuple(sorted(ren[i] for i in m)): c for m, c in p.items()} for p in res.rows]
        if modular_basis(rows, len(vs), PRIMES[0], limit=5000) is None:   # 1 in the ideal mod p: certify over Q
            G, _ = groebner(rows, len(vs), prime=None)
            if G == [{(): F(1)}]:
                return Result("empty", None, res.subst, "groebner")
    return Result(res.status, res.rows, res.subst, used)


def point_of(res, n):
    """The solution of a Result with status "point" as a list of n Fractions."""
    return [res.subst[k].get((), F(0)) for k in range(n)]


# ------------------------------------------------------------------------------------------------ Groebner bases
def _ctx(n):
    import flint
    return flint.fmpz_mpoly_ctx.get(tuple(f"x{i}" for i in range(n)), "degrevlex")


def to_fmpz(p, ctx):
    """a polynomial with rational coefficients times the lcm of its denominators (an fmpz_mpoly of ctx)."""
    import math
    den = 1
    for c in p.values():
        den = den * c.denominator // math.gcd(den, c.denominator)
    n = ctx.nvars()
    d = {}
    for m, c in p.items():
        e = [0] * n
        for i in m:
            e[i] += 1
        d[tuple(e)] = int(c * den)
    return ctx.from_dict(d)


def _lcm(a, b):
    return tuple(max(x, y) for x, y in zip(a, b))


def _coprime(a, b):
    return all(x == 0 or y == 0 for x, y in zip(a, b))


def _divides(a, b):
    return all(x <= y for x, y in zip(a, b))


class _Buchberger:
    """Buchberger's algorithm (normal selection, Gebauer-Moeller criteria), exactly over Q or modulo a prime p.

    Over Q the polynomials are FLINT fmpq_mpoly, monic, and a reduction runs term by term (no fraction-free growth).
    Modulo p they are fmpz_mpoly with residues in [0, p), monic, in the variables and one dummy variable w that no
    leading monomial contains; FLINT reduces in C (quasi-division by monic divisors is exact division), and
    rem(f + w) = rem(f) + w has content 1, so the primitive part FLINT returns gives the exact remainder over Z, whose
    residues are the remainder modulo p.  With `trace` (the pairs that reduced to non-zero in a modular run) only those
    pairs are reduced: the exact run follows the modular one."""

    def __init__(self, n, p=None, trace=None):
        import flint
        self.flint, self.n, self.p, self.trace = flint, n, p, trace
        names = tuple(f"x{i}" for i in range(n))
        if p:
            self.ctx = flint.fmpz_mpoly_ctx.get(names + ("w",), "degrevlex")
            self.w = self.ctx.gens()[n]
            self.wexp = tuple([0] * n + [1])
        else:
            self.ctx = flint.fmpq_mpoly_ctx.get(names, ordering="degrevlex")
        self.G, self.LM, self.alive, self.pairs, self.useful = [], [], [], [], []
        self.reductions = 0
        self._divisor = {}

    # -- arithmetic
    def residues(self, f, monic=False):
        p = self.p
        d = {e: int(c) % p for e, c in zip(f.monoms(), f.coeffs())}
        d = {e: c for e, c in d.items() if c}
        if not d:
            return self.ctx.from_dict({})
        g = self.ctx.from_dict(d)
        if not monic:
            return g
        inv = pow(int(g.leading_coefficient()), -1, p)
        return self.ctx.from_dict({e: c * inv % p for e, c in zip(g.monoms(), g.coeffs())})

    def poly(self, q):
        import flint
        d = {}
        for m, c in q.items():
            e = [0] * (self.n + (1 if self.p else 0))
            for i in m:
                e[i] += 1
            c = F(c)
            d[tuple(e)] = (c.numerator % self.p * pow(c.denominator, -1, self.p) % self.p if self.p
                           else flint.fmpq(c.numerator, c.denominator))
        f = self.ctx.from_dict(d)
        return self.monic(f) if not f.is_zero() else f

    def monic(self, f):
        return self.residues(f, monic=True) if self.p else f / f.leading_coefficient()

    def nf(self, f, skip=None):
        """the full normal form of f modulo the live basis (optionally without element `skip`)."""
        live = [i for i in range(len(self.G)) if self.alive[i] and i != skip]
        if f.is_zero() or not live:
            return f
        if self.p:
            vec = self.flint.fmpz_mpoly_vec([self.G[i] for i in live], self.ctx)
            P = (f + self.w).reduction_primitive_part(vec)
            mons = P.monoms()
            cw = int(P.coeffs()[mons.index(self.wexp)]) if self.wexp in mons else 0
            if cw not in (1, -1):
                raise ArithmeticError("the dummy variable lost its coefficient")
            r = P - self.w if cw == 1 else -P - self.w
            return self.residues(r) if not r.is_zero() else r
        cache = self._divisor if skip is None else {}       # monomial -> index of a live divisor (or -1)
        LM, G = self.LM, self.G
        term = self.ctx.term
        rem = {}
        while not f.is_zero():
            m = f.monomial(0)
            c = f.coefficient(0)
            i = cache.get(m)
            if i is None:
                i = next((k for k in live if all(x <= y for x, y in zip(LM[k], m))), -1)
                cache[m] = i
            if i >= 0:
                f = f - term(exp_vec=tuple(y - x for x, y in zip(LM[i], m)), coeff=c) * G[i]
            else:
                rem[m] = c
                f = f - term(exp_vec=m, coeff=c)
        return self.ctx.from_dict(rem)

    def spoly(self, i, j):
        m = _lcm(self.LM[i], self.LM[j])
        one = 1
        ta = self.ctx.term(exp_vec=tuple(x - y for x, y in zip(m, self.LM[i])), coeff=one)
        tb = self.ctx.term(exp_vec=tuple(x - y for x, y in zip(m, self.LM[j])), coeff=one)
        s = ta * self.G[i] - tb * self.G[j]                 # both monic
        return self.residues(s) if self.p and not s.is_zero() else s

    # -- the algorithm
    def add(self, h):
        h = self.monic(h)
        lh = h.monomial(0)
        k = len(self.G)
        LM = self.LM
        new = [(_lcm(LM[i], lh), i) for i in range(k) if self.alive[i]]
        keep = [a for a in new if not any(b[0] != a[0] and _divides(b[0], a[0]) for b in new)]
        seen = {}
        for a in keep:
            seen.setdefault(a[0], a)
        keep = [(m, i, k) for m, i in seen.values() if not _coprime(LM[i], lh)]
        self.pairs = [(m, i, j) for (m, i, j) in self.pairs
                      if not (_divides(lh, m) and _lcm(LM[i], lh) != m and _lcm(LM[j], lh) != m)] + keep
        self.G.append(h)
        LM.append(lh)
        self.alive.append(True)
        for i in range(k):
            if self.alive[i] and _divides(lh, LM[i]):
                self.alive[i] = False
        self._divisor = {}

    def run(self, polys, log=None, limit=None):
        """True when 1 is in the ideal; otherwise the basis is in self.G (the live elements).  With `limit`, at most that
        many S-pairs are reduced (self.aborted is then True)."""
        self.aborted = False
        for q in polys:
            if not q:
                continue
            h = self.nf(self.poly(q))
            if not h.is_zero():
                if h.is_constant():
                    return True
                self.add(h)
        steps = 0
        while self.pairs:
            self.pairs.sort(key=lambda a: (sum(a[0]), a[1], a[2]))
            m, i, j = self.pairs.pop(0)
            if self.trace is not None and (i, j) not in self.trace:
                continue
            if limit is not None and steps >= limit:
                self.aborted = True
                return False
            h = self.nf(self.spoly(i, j))
            steps += 1
            if not h.is_zero():
                if h.is_constant():
                    return True
                self.useful.append((i, j))
                self.add(h)
            if log and steps % 500 == 0:
                log(f"    groebner{' mod p' if self.p else ''}: {steps} pairs reduced, {len(self.G)} elements, "
                    f"{len(self.pairs)} pairs left, degree {sum(m)}")
        self.reductions = steps
        return False

    def reduced(self):
        """the reduced Groebner basis (each live element's tail reduced by the others)."""
        out = []
        for i in range(len(self.G)):
            if self.alive[i]:
                lt = self.ctx.term(exp_vec=self.LM[i], coeff=1)
                out.append(lt + self.nf(self.G[i] - lt, skip=i))
        return out

    def to_dicts(self, basis):
        """polynomial dicts (coefficients Fractions; modulo p the residues as integers)."""
        out = []
        for g in basis:
            d = {}
            for e, c in zip(g.monoms(), g.coeffs()):
                d[tuple(i for i, k in enumerate(e[:self.n]) for _ in range(k))] = (F(int(c)) if self.p
                                                                                    else F(int(c.p), int(c.q)))
            out.append(d)
        return sorted(out, key=lambda q: _dk(_lead_of(q, self.n)), reverse=True)


GUIDE_PRIME = 2 ** 31 - 1


def is_groebner(G, n):
    """FLINT's Buchberger criterion for polynomial dicts with rational coefficients (exact, over Z)."""
    import flint
    ctx = _ctx(n)
    return flint.fmpz_mpoly_vec([to_fmpz(g, ctx) for g in G], ctx).is_groebner()


def groebner(polys, n, prime=GUIDE_PRIME, log=None):
    """The reduced Groebner basis (degrevlex, x_0 > x_1 > ...) of the ideal of polys over Q, exactly.  A run modulo
    `prime` records which S-pairs reduce to non-zero; the exact run over Q reduces only those, in the same order.  Every
    element of the exact basis is derived from the input by exact ring operations, the input is reduced into it, and the
    reduced basis is checked with FLINT's Buchberger criterion (is_groebner): so it is the reduced Groebner basis of the
    ideal whatever the prime (an unlucky prime makes the check fail, and the exact run is repeated without the guide).
    Returns (list of monic polynomial dicts, info); [{(): 1}] when 1 is in the ideal."""
    info = {"prime": prime}
    one = [{(): F(1)}]
    trace = None
    if prime:
        g = _Buchberger(n, prime)
        if g.run(polys, log):
            info["guide"] = "1 in the ideal modulo p"
        else:
            trace = set(g.useful)
            info.update({"guide_reductions": g.reductions, "guide_pairs": len(g.useful)})
    for tr, how in ([(trace, "traced")] if trace is not None else []) + [(None, "untraced")]:
        b = _Buchberger(n, None, tr)
        if b.run(polys, log):
            info["exact"] = how
            return one, info
        G = b.to_dicts(b.reduced())
        if is_groebner(G, n):
            info.update({"exact": how, "exact_reductions": b.reductions})
            return G, info
        if log:
            log("    groebner: the traced basis fails Buchberger's criterion; exact run without the guide")
    raise ArithmeticError("the exact basis fails Buchberger's criterion")


def _exps(m, n):
    e = [0] * n
    for i in m:
        e[i] += 1
    return tuple(e)


def _dk(e):
    """degrevlex key (larger = larger monomial)."""
    return (sum(e), tuple(-x for x in reversed(e)))


def _lead_of(p, n):
    return max((_exps(m, n) for m in p), key=_dk)


def standard_monomials(G, n):
    """The exponent vectors outside the leading-term ideal of a zero-dimensional Groebner basis (ArithmeticError if the
    ideal is not zero-dimensional)."""
    leads = [_lead_of(g, n) for g in G]
    pure = {}
    for e in leads:
        nz = [i for i, x in enumerate(e) if x]
        if len(nz) == 1:
            pure[nz[0]] = min(pure.get(nz[0], e[nz[0]]), e[nz[0]])
    if len(pure) < n:
        raise ArithmeticError("the ideal is not zero-dimensional")
    out = [e for e in itertools.product(*[range(pure[i]) for i in range(n)])
           if not any(_divides(lm, e) for lm in leads)]
    return sorted(out, key=_dk)


def normal_forms(G, n):
    """{exponent vector: normal form as {standard monomial index: Fraction}} for the standard monomials and their
    products with the variables (the border), computed degree by degree from the monic basis G."""
    B = standard_monomials(G, n)
    idx = {e: k for k, e in enumerate(B)}
    lead = {}
    for g in G:
        e = _lead_of(g, n)
        lead[e] = {_exps(m, n): -c for m, c in g.items() if _exps(m, n) != e}      # e = sum c_m m modulo G
    nf = {e: {k: F(1)} for e, k in idx.items()}

    def reduce(e):
        if e in nf:
            return nf[e]
        for lm, tail in lead.items():
            if _divides(lm, e):
                q = tuple(x - y for x, y in zip(e, lm))
                out = {}
                for m, c in tail.items():
                    for k, v in reduce(tuple(x + y for x, y in zip(m, q))).items():
                        out[k] = out.get(k, F(0)) + c * v
                nf[e] = {k: v for k, v in out.items() if v}
                return nf[e]
        raise ArithmeticError("a monomial is neither standard nor reducible")
    border = sorted({tuple(x + (j == i) for j, x in enumerate(b)) for b in B for i in range(n)}, key=_dk)
    for e in border:
        reduce(e)
    return B, nf


def multiplication_matrices(G, n):
    """The matrices of multiplication by x_0, ..., x_{n-1} on Q[x]/I in the basis of standard monomials (flint fmpq_mat,
    columns = images of the basis)."""
    import flint
    B, nf = normal_forms(G, n)
    out = []
    for i in range(n):
        M = flint.fmpq_mat(len(B), len(B))
        for j, b in enumerate(B):
            e = tuple(x + (k == i) for k, x in enumerate(b))
            for r, c in nf[e].items():
                M[r, j] = flint.fmpq(c.numerator, c.denominator)
        out.append(M)
    return B, out


def trace_form_rank(G, n):
    """(dim Q[x]/I, rank of the trace form) for a zero-dimensional Groebner basis G: the second number is the number of
    distinct complex solutions (Stickelberger's theorem; char 0)."""
    import flint
    B, X = multiplication_matrices(G, n)
    N = len(B)
    I = flint.fmpq_mat(N, N)
    for i in range(N):
        I[i, i] = 1
    mats = []
    for b in B:                                   # the matrix of multiplication by the standard monomial b
        M = I
        for i, k in enumerate(b):
            for _ in range(k):
                M = X[i] * M
        mats.append(M)
    # Tr(M_a M_b) = sum_{r,s} (M_a)_{rs} (M_b)_{sr}: one product of an N x N^2 and an N^2 x N matrix
    A = flint.fmpq_mat(N, N * N)
    Bt = flint.fmpq_mat(N * N, N)
    for a, M in enumerate(mats):
        for r in range(N):
            for s in range(N):
                x = M[r, s]
                if x != 0:
                    A[a, r * N + s] = x
                    Bt[s * N + r, a] = x
    T = A * Bt
    return N, T.rank()


# ------------------------------------------------------------------------------------------------ modular reconstruction
PRIMES = (2 ** 31 - 1, 2147483629, 2147483587, 2147483579, 2147483563, 2147483549, 2147483543, 2147483497)


def modular_basis(polys, n, p, log=None, limit=None):
    """the reduced Groebner basis of the ideal modulo p (dicts with residues), or None when 1 is in it ("aborted" when
    `limit` S-pairs did not finish it)."""
    b = _Buchberger(n, p)
    if b.run(polys, log, limit):
        return None
    if b.aborted:
        return "aborted"
    return b.to_dicts(b.reduced())
