"""The constructions of the paper for Nos. 237 and 454, computed directly (data/identifications.json records other
constructions with the same characters; the two agree on 16 coefficients).

`permutation(index=237)`  (U (x) U)^{S_2}, U = G2,1.  Simple modules: one for each pair M != N of simple U-modules, chi_M chi_N; two for
    each M, (chi_M(q)^2 +- chi_M(q^2)) / 2; two for each twisted module T(M) = M with L_0/2 + c/16, the parts of chi_M(q^(1/2)) of the
    two classes of weights modulo 1.
`commutant_468()`  Com_X(A1,8), X = Ex(E7,1 x A1,5), A1,8 the diagonal of A1,5 and of the sl_2 of three orthogonal roots of e_7.
    E7,1 restricts to D4,1 x A1,1^3 (`E7_BRANCHING`, checked on the characters), and L(l) x L(e) of A1,k x A1,1 is the sum of
    L(m) x M_{l+1, m+1} over m = l + e mod 2 (Goddard-Kent-Olive), M the modules of the minimal model with 1 <= l+1 <= k+1.  For
    every X-module M and every orbit {m, 8 - m}, m even, this gives the character of the multiplicity space, the module (w, M); over
    the fixed point m = 4 there are two modules and the sum of their characters.  "occurs_in_H": the labels m with L(m) in X
    itself (a non-zero multiplicity space in the vacuum module), which Lemma dualpairs needs (voaclass.identify, No. 454).
"""
import collections
from fractions import Fraction as F

from ..standard import blocks as B

E7_BRANCHING = {0: [((0, 0, 0, 0), (0, 0, 0)), ((1, 0, 0, 0), (0, 1, 1)), ((0, 0, 1, 0), (1, 0, 1)), ((0, 0, 0, 1), (1, 1, 0))],
                1: [((0, 0, 0, 0), (1, 1, 1)), ((1, 0, 0, 0), (1, 0, 0)), ((0, 0, 1, 0), (0, 1, 0)), ((0, 0, 0, 1), (0, 0, 1))]}


def _add(acc, h, ser, n):
    """acc: {exponent: coefficient}, exponents below the bound kept by the caller."""
    for m, x in enumerate(ser):
        if x:
            acc[h + m] += int(x)


def _series(acc, n):
    h = min(e for e, x in acc.items() if x)
    if any((e - h).denominator != 1 for e, x in acc.items() if x):
        raise ArithmeticError("the weights of a module differ modulo 1")
    return h, [acc.get(h + m, 0) for m in range(n)]


def permutation(index=237, key="G2,1", n=16):
    from .. import data
    b = B.block(key)
    N = 2 * n + 4
    mods = [(b.h(l), [int(x) for x in b.series(l, N)]) for l in b.labels()]
    out = []
    for i, (h, s) in enumerate(mods):
        for h2, s2 in mods[i + 1:]:
            out.append((h + h2, B.mul(s, s2, n)))
        sq, tw = B.mul(s, s, N), [s[m // 2] if m % 2 == 0 else 0 for m in range(N)]
        for sign in (1, -1):
            acc = collections.Counter({2 * h + m: (x + sign * y) // 2 for m, (x, y) in enumerate(zip(sq, tw))})
            if any((x + y) % 2 for x, y in zip(sq, tw)):
                raise ArithmeticError("an eigenspace is not integral")
            out.append(_series(acc, n))
        for p in (0, 1):
            out.append(_series(collections.Counter({h / 2 + F(b.c) / 16 + F(m, 2): s[m] for m in range(p, N, 2)}), n))
    cand = data.candidate(index)
    want = collections.Counter((F(h), tuple(ch[:n])) for h, ch in zip(cand["h"], cand["characters"]))
    return {"candidate": index, "modules": len(out),
            "identified": collections.Counter((h, tuple(s)) for h, s in out) == want and 2 * F(b.c) == F(cand["c"])}


def _step(k, state, e, n):
    """L(l) x L(e) of A1,k x A1,1 -> {m: L(m) of A1,k+1 times the module (l+1, m+1) of the minimal model}: `state` maps l to
    {exponent: coefficient}."""
    vir = B.block(f"M({k + 3},{k + 2})")
    out = collections.defaultdict(collections.Counter)
    for l, acc in state.items():
        for m in range((l + e) % 2, k + 2, 2):
            lab = vir.canonical((l + 1, m + 1))
            h, ser = vir.h(lab), vir.series(lab, n)
            for x, a in acc.items():
                for t, y in enumerate(ser):
                    if a and y and x + h + t < n + 1:
                        out[m][x + h + t] += a * int(y)
    return out


def commutant_468(n=16):
    from .. import data
    d4, a1, e7 = B.block("D4,1"), B.block("A1,1"), B.block("E7,1")
    for e, lab in ((0, e7.vacuum()), (1, next(l for l in e7.labels() if l != e7.vacuum()))):
        acc = collections.Counter()
        for d, abc in E7_BRANCHING[e]:
            s = [int(x) for x in d4.series(d, n)]
            for a in abc:
                s = B.mul(s, a1.series((a,), n), n)
            _add(acc, d4.h(d) + sum(a1.h((a,)) for a in abc), s, n)
        h, s = _series(acc, n - 2)
        if h != e7.h(lab) or s != [int(x) for x in e7.series(lab, n - 2)]:
            raise ArithmeticError("the branching of E7,1 is wrong")
    cand = data.candidate(454)
    spaces = {}
    for l in (0, 2, 4):
        total = collections.defaultdict(collections.Counter)
        for e, l5 in ((0, l), (1, 5 - l)):
            for d, abc in E7_BRANCHING[e]:
                state = {l5: collections.Counter({d4.h(d) + m: int(x) for m, x in enumerate(d4.series(d, n + 2))})}
                for k, a in zip((5, 6, 7), abc):
                    state = _step(k, state, a, n)
                for m, acc in state.items():
                    total[m].update(acc)
        for m, acc in total.items():
            if m % 2:
                raise ArithmeticError("an odd label occurs in X")
            spaces[l, m] = _series(collections.Counter({x: a for x, a in acc.items() if x < n}), n - 2)
    got = collections.Counter()
    for l in (0, 2, 4):
        if any(spaces[l, m] != spaces[l, 8 - m] for m in (0, 2)):
            raise ArithmeticError("the multiplicity spaces of an orbit differ")
        for m in (0, 2):
            got[(spaces[l, m][0], tuple(spaces[l, m][1]))] += 1
        h, s = spaces[l, 4]
        if any(x % 2 for x in s):
            raise ArithmeticError("the sum of two modules over the fixed point is odd")
        got[(h, tuple(x // 2 for x in s))] += 2
    want = collections.Counter((F(h), tuple(ch[:n - 2])) for h, ch in zip(cand["h"], cand["characters"]))
    c = F(e7.c) + F(B.block("A1,5").c) - F(B.block("A1,8").c)
    # the labels m of A1,8 whose module L(m) occurs in H itself (l = 0): the multiplicity space is not zero
    in_H = sorted(m for (l, m), (_, s) in spaces.items() if l == 0 and any(s))
    return {"candidate": 454, "modules": sum(got.values()), "vacuum": spaces[0, 0][1][:4], "occurs_in_H": in_H,
            "identified": got == want and c == F(cand["c"])}
