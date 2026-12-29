"""Spectral assignments and gauge cases of the searches of Nos. 198, 368 and 369 (voaclass.classify.searches).

A system S (voaclass.classify.cutspace.equations) describes a vector x fixed by a torus s, in d coordinates.  x_(1) preserves the
s-charge blocks of U_1, and its spectrum is known.  A spectral assignment distributes the spectrum over the blocks: the torus
lies in the kernel; blocks of charges lambda and -lambda carry the same eigenvalues; on a block of charge lambda every eigenvalue
beta is bounded: |lambda|^2 <= 2 (1 - beta), or a weaker bound given by the caller.  It fixes the traces of x_(1) and x_(1)^2 on every block: linear and quadratic
equations.  The tree search keeps an assignment only if the linear equations (with those of S) are consistent: their
consistency is a set of linear conditions on the block traces (the left kernel of the coefficient matrix), checked as soon as the
blocks involved are assigned.

    spectral_assignments(S, spectrum, torus)  -> (assignments, block Z of charge zero, one block of each opposite pair, nodes)
    trace_polynomials(S, Z, pairs), assignment_system(S, traces, assignment)  -> the system of one assignment
    flag_gauge(weights, charged)              -> the normalizations of a complementary torus
"""
import itertools
import math
from fractions import Fraction as F
from functools import lru_cache

import flint

from . import ideals
from .weight2 import _fq, _tf


def _rank(vectors):
    return _rank_cached(tuple(tuple(F(x) for x in v) for v in vectors))


@lru_cache(maxsize=None)
def _rank_cached(vectors):
    if not vectors:
        return 0
    return flint.fmpq_mat([[_fq(x) for x in v] for v in vectors]).rank()


def _lcm_den(row):
    den = 1
    for x in row:
        den = den * x.denominator // math.gcd(den, x.denominator)
    return den


# ------------------------------------------------------------------------------------------------ gauge cases
def flag_gauge(weights, charged, ranks=None, order=None):
    """The flag gauge cases of the torus acting on the charged coordinates with the given weights: for each set `combo`
    of charged coordinates with independent weights (of the full rank, or of every rank in `ranks`), those coordinates
    are 1 and every other charged coordinate whose weight is independent of the weights of the chosen coordinates
    before it (in `order`, default by index) is 0.  [(combo, {index: value})]."""
    order = list(order or charged)
    pos = {c: k for k, c in enumerate(order)}
    full = _rank([weights[m] for m in order])
    out = []
    for r in (ranks if ranks is not None else [full]):
        for combo in itertools.combinations(order, r):
            if _rank([weights[m] for m in combo]) < len(combo):
                continue
            g = {}
            for m in order:
                if m in combo:
                    continue
                prev = [weights[c] for c in combo if pos[c] < pos[m]]
                if _rank(prev + [weights[m]]) > _rank(prev):
                    g[m] = F(0)
            for c in combo:
                g[c] = F(1)
            out.append((list(combo), g))
    return out


# ------------------------------------------------------------------------------------------------ spectral assignments
def _blocks(S):
    """the charge-zero block Z and one block of each pair of opposite charges [(charge, indices)]."""
    by = {}
    for a, c in enumerate(S["charges"]):
        by.setdefault(c, []).append(a)
    zero = tuple(F(0) for _ in S["charges"][0])
    Z = by.get(zero, [])
    pairs, seen = [], set()
    for c, idx in sorted(by.items()):
        if c == zero or c in seen:
            continue
        neg = tuple(-x for x in c)
        seen.update((c, neg))
        if len(by.get(neg, [])) != len(idx):
            raise ArithmeticError("opposite charge blocks of different sizes")
        pairs.append((c, idx))
    return Z, pairs


def _multisets(values, k, caps):
    if k == 0:
        yield ()
        return
    if not values:
        return
    v, rest = values[0], values[1:]
    for m in range(min(k, caps.get(v, 0)), -1, -1):
        for tail in _multisets(rest, k - m, caps):
            yield (v,) * m + tail


def spectral_assignments(S, spectrum, torus=2, bound=None):
    """bound: {charge: b}, eigenvalues beta <= b on the block (default 1 - |charge|^2 / 2).  The spectral assignments of the module docstring: (list of (multisets per block pair, multiset of the charge-zero
    block beyond the torus), Z, pairs, nodes of the search)."""
    d = S["d"]
    Z, pairs = _blocks(S)
    Gi = flint.fmpq_mat([[_fq(x) for x in r] for r in S["gram"]]).inv()

    def norm(c):
        v = flint.fmpq_mat(len(c), 1, [_fq(x) for x in c])
        return _tf((v.transpose() * Gi * v)[0, 0])
    dist = {v: (m - torus if v == 0 else m) for v, m in spectrum.items()}
    dist = {v: m for v, m in dist.items() if m > 0}
    values = sorted(dist)
    allowed = [[v for v in values if v <= (bound[c] if bound else 1 - norm(c) / 2)] for c, _ in pairs]
    A = S["acts"]
    trace = lambda idx: [sum((A[i].get((a, a), F(0)) for a in idx), F(0)) for i in range(d)]      # noqa: E731
    forms = [trace(idx) for _, idx in pairs] + ([trace(Z)] if Z else [])
    K = len(forms)
    base = []
    for p in S["eqs"]:
        if p and all(len(m) <= 1 for m in p) and any(len(m) == 1 for m in p):
            v = [F(0)] * d
            for m, c in p.items():
                if m:
                    v[m[0]] = c
            base.append((v, -p.get((), F(0))))
    # consistency of [base; forms] t = [b; s]: y_B b + y_L s = 0 for the left kernel vectors y
    rows = [v for v, _ in base] + forms
    dens = [_lcm_den(r) for r in rows]
    MT = flint.fmpz_mat([[int(rows[r][i] * dens[r]) for r in range(len(rows))] for i in range(d)])
    Y, nul = MT.nullspace()
    order = sorted(range(len(pairs)), key=lambda k: (len(allowed[k]), -len(pairs[k][1])))
    pos = {k: j for j, k in enumerate(order)}
    if Z:
        pos[K - 1] = len(order)
    cons = []
    for c in range(nul):
        y = [F(int(Y[r, c])) * dens[r] for r in range(len(rows))]
        yB, yL = y[:len(base)], y[len(base):]
        cons.append((yL, -sum((a * b for a, (_, b) in zip(yB, base)), F(0))))
    checks = {j: [] for j in range(len(order) + 1)}
    if cons:
        cols = sorted(range(K), key=lambda k: -pos[k])          # echelon: each condition checked at its latest block
        R, rk = flint.fmpq_mat([[_fq(yL[k]) for k in cols] + [_fq(c0)] for yL, c0 in cons]).rref()
        for r in range(rk):
            row = [_tf(R[r, j]) for j in range(K + 1)]
            nzc = [j for j in range(K) if row[j] != 0]
            if not nzc:
                return [], Z, pairs, 0                          # the linear equations alone are inconsistent
            checks[pos[cols[nzc[0]]]].append(({cols[j]: row[j] for j in nzc}, row[K]))
    out, s, nodes = [], [None] * K, [0]

    def ok(j):
        return all(sum((v * s[k] for k, v in vec.items()), F(0)) == c0 for vec, c0 in checks[j])

    def rec(j, caps, chosen):
        nodes[0] += 1
        if j == len(order):
            rest = tuple(v for v in values for _ in range(caps[v]))
            if len(rest) == len(Z) - torus:
                if Z:
                    s[K - 1] = sum(rest, F(0))
                if ok(j):
                    out.append((tuple(chosen[k] for k in range(len(pairs))), rest))
            return
        k = order[j]
        for ms in _multisets(allowed[k], len(pairs[k][1]), {v: caps[v] // 2 for v in values}):
            s[k] = sum(ms, F(0))
            if not ok(j):
                continue
            cc = dict(caps)
            for v in ms:
                cc[v] -= 2
            chosen[k] = ms
            rec(j + 1, cc, chosen)
            del chosen[k]
    rec(0, {v: dist[v] for v in values}, {})
    return out, Z, pairs, nodes[0]


def _block_trace(A, idx, d, power):
    """tr (sum_i t_i A_i on the block idx)^power, power 1 or 2, as a polynomial."""
    out = {}
    sidx = set(idx)
    if power == 1:
        for i in range(d):
            c = sum((A[i].get((a, a), F(0)) for a in idx), F(0))
            if c:
                out[(i,)] = c
        return out
    sub = [{(a, b): x for (a, b), x in A[i].items() if a in sidx and b in sidx} for i in range(d)]
    for i in range(d):
        if not sub[i]:
            continue
        for j in range(i, d):
            if not sub[j]:
                continue
            c = sum((x * sub[j].get((b, a), F(0)) for (a, b), x in sub[i].items()), F(0))
            if i != j:
                c *= 2
            if c:
                out[(i, j)] = c
    return out


def trace_polynomials(S, Z, pairs):
    """[(tr x_(1), tr x_(1)^2 or None) per block pair] + [(the same for Z)] (without constants)."""
    d, A = S["d"], S["acts"]
    out = [(_block_trace(A, idx, d, 1), _block_trace(A, idx, d, 2) if len(idx) > 1 else None) for _, idx in pairs]
    if Z:
        out.append((_block_trace(A, Z, d, 1), _block_trace(A, Z, d, 2)))
    return out


def assignment_system(S, traces, assignment):
    """the system of one spectral assignment: S's equations and the block traces of x_(1) and x_(1)^2."""
    chosen, rest = assignment
    eqs = list(S["eqs"])
    for (t1, t2), ms in zip(traces, list(chosen) + ([rest] if len(traces) > len(chosen) else [])):
        eqs.append(ideals.add_constant(t1, -sum(ms, F(0))))
        if t2 is not None:
            eqs.append(ideals.add_constant(t2, -sum((v * v for v in ms), F(0))))
    return [p for p in eqs if p]
