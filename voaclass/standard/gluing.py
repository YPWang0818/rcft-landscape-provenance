"""Gluings along an Ising or a Fibonacci subcategory, checked from the matrices rho(S) of the two factors.

A and B are strongly rational, C a fusion subcategory of the A-modules and C' one of the B-modules, both of rank 2 (Fibonacci) or 3
(Ising), with opposite twists.  A modular category with these fusion rules is determined by its twists, so C and C' are
braid-reversed equivalent and V = sum_l C_l (x) C'_l is a vertex operator algebra (paper, (I4)(a), (b)).  Its modules are

    V(i, j) = sum_l (C_l x i) (x) (C'_l x j),        i, j in the centralizers of C and of C'.

For each candidate of GLUINGS the fusion rules of A and of B are computed by the Verlinde formula (`voaclass.standard.modular`; for an
extension of type E_6 of a minimal model, rho(S) consists of block sums of Cardy's matrix, `e6`), and `verify(index)` checks:

  * C and C' are closed under fusion, self-dual, and their twists are opposite;
  * i centralizes C when theta(C_l x i) = theta(C_l) theta(i) for all l; every C_l x i is simple, and (l, i) -> C_l x i is a bijection
    onto the simple objects of A (so C is modular); likewise for B;
  * the characters of the V(i, j), computed from those of A and B, are those of the candidate (n coefficients), the central charges agree.

`glued_datum(index)` places the glued algebra on the candidate's record without a list of modular data: by (I4)(a) its category is
the Deligne product of the two centralizers, whose fusion rules (restricted from those of A and of B, closed under fusion) and
twists are computed here; the product is matched with the record by fusion rules and twists (`modular.record_bijection`), which
determine S (balancing equation).  Used by `voaclass.identify` for No. 584 (route "gluing, exact").
"""
import collections
from fractions import Fraction as F

from . import blocks as B
from . import modular
from .extension import characters

# candidate: (blocks, generators) of A and of B; ("E6", key) is the extension of type E_6 of a minimal model
GLUINGS = {
    33: ((["F4,1"], []), (["M(6,5)"], [])),
    254: ((["A1,4", "B4,1"], []), (["M(5,4)"], [])),
    259: ((["A1,8"], [((8,),)]), (["M(6,5)"], [])),
    305: ((["D5,1", "M(5,4)"], [((1, 0, 0, 0, 0), (1, 4))]), ("E6", "M(12,11)")),
    562: ((["A1,5", "B2,1"], []), (["M(5,4)"], [])),
    584: ((["M(5,4)"], []), ("E6", "M(13,12)")),
}
E6_BLOCKS = ((1, 7), (4, 8), (5, 11))


def e6(key, n):
    """(c, weights, characters, fusion, vacuum) of the extension of the minimal model `key` along the E_6 invariant of su(2)_10."""
    from flint import acb, ctx
    b, S = B.block(key), modular.block_S(key)
    at = 0 if b.pp == 12 else 1                                    # the Kac label in 1, ..., 11 carries the invariant
    if (b.pp, b.p)[at] != 12:
        raise ValueError(f"{key} has no extension of type E_6")
    lab = lambda x, other: b.canonical((other, x) if at else (x, other))                                  # noqa: E731
    mods = []
    for other in range(1, (b.p, b.pp)[at]):
        for bl in E6_BLOCKS:
            m = frozenset(lab(x, other) for x in bl)
            if m not in mods:
                mods.append(m)
    if len(set().union(*mods)) != sum(map(len, mods)):
        raise ArithmeticError("the E_6 blocks overlap")
    old = ctx.prec
    ctx.prec = modular.PREC
    try:
        M = [[None] * len(mods) for _ in mods]
        for i, X in enumerate(mods):
            for y in b.labels():
                z = sum((S[(x, y)] for x in X), acb(0))
                j = next((j for j, Y in enumerate(mods) if y in Y), None)
                if j is None:
                    if not z.contains(0):
                        raise ArithmeticError("the block characters do not close under S")
                elif M[i][j] is None:
                    M[i][j] = z
                elif not (M[i][j] - z).contains(0):
                    raise ArithmeticError("the block characters do not close under S")
        v = next(i for i, m in enumerate(mods) if b.vacuum() in m)
        N = modular.verlinde(M, v, key)
    finally:
        ctx.prec = old
    hs, chars = [], []
    for m in mods:
        h = min(b.h(x) for x in m)
        ser = [0] * n
        for x in m:
            d = b.h(x) - h
            if d.denominator != 1:
                raise ArithmeticError("the weights of an E_6 block differ modulo 1")
            for t, a in enumerate(b.series(x, n)):
                if t + int(d) < n:
                    ser[t + int(d)] += int(a)
        hs.append(h)
        chars.append(ser)
    return F(b.c), hs, chars, N, v


def factor(spec, n):
    if spec[0] == "E6":
        return e6(spec[1], n)
    keys, gens = spec
    V = modular.datum(keys, gens)
    ch = characters(keys, V["modules"], n)
    return sum(F(B.block(k).c) for k in keys), V["h"], [[int(x) for x in c] for _, c in ch], V["fusion"], V["vacuum"]


def subcategories(D):
    """[(C, table)]: the self-dual fusion subcategories C (vacuum first) of Fibonacci or Ising type that split off, with
    table[l][i] = the simple object C_l x i for i in the centralizer."""
    _, h, _, N, v = D
    r, out = len(h), []
    for a in range(r):
        sq = [k for k in range(r) if N[a][a][k]]
        if a == v or any(N[a][a][k] != 1 for k in sq) or v not in sq or len(sq) != 2:
            continue
        x = next(k for k in sq if k != v)
        if x == a:
            C = [v, a]                                                       # Fibonacci: a x a = 1 + a
        elif [N[x][x][k] for k in range(r)] == [int(k == v) for k in range(r)] and [N[a][x][k] for k in range(r)] == [int(k == a) for k in range(r)]:
            C = [v, x, a]                                                    # Ising: a x a = 1 + x, x x x = 1, a x x = a
        else:
            continue
        table = [[] for _ in C]
        for i in range(r):
            prod = [[k for k in range(r) if N[c][i][k]] for c in C]
            if all((h[k] - h[c] - h[i]).denominator == 1 for c, ks in zip(C, prod) for k in ks):
                if any(len(ks) != 1 or N[c][i][ks[0]] != 1 for c, ks in zip(C, prod)):
                    raise ArithmeticError("a product with an object of the centralizer is not simple")
                for row, ks in zip(table, prod):
                    row.append(ks[0])
        if sorted(sum(table, [])) == list(range(r)):
            out.append((C, table))
    return out


def _glued_modules(DA, DB, TA, TB, n):
    """Counter of (lowest weight, n coefficients) of the modules V(i, j) of the gluing with tables TA, TB."""
    got = collections.Counter()
    for i in range(len(TA[0])):
        for j in range(len(TB[0])):
            terms = [(DA[1][ra[i]] + DB[1][rb[j]], B.mul(DA[2][ra[i]], DB[2][rb[j]], n)) for ra, rb in zip(TA, TB)]
            h = min(t[0] for t in terms)
            ser = [0] * n
            for ht, s in terms:
                if (ht - h).denominator != 1:
                    raise ArithmeticError("the summands of a module have different twists")
                for m, x in enumerate(s):
                    if m + int(ht - h) < n:
                        ser[m + int(ht - h)] += int(x)
            got[(h, tuple(ser))] += 1
    return got


def _gluings(index, n):
    """(DA, DB, [(CA, TA, CB, TB)]): the factors of GLUINGS[index] and the pairs of subcategories of the same type with opposite
    twists whose gluing has the candidate's characters on n coefficients."""
    from .. import data
    cand = data.candidate(index)
    DA, DB = (factor(s, n) for s in GLUINGS[index])
    want = collections.Counter((F(h), tuple(ch[:n])) for h, ch in zip(cand["h"], cand["characters"]))
    found = []
    for CA, TA in subcategories(DA):
        for CB, TB in subcategories(DB):
            if len(CA) != len(CB) or any((DA[1][x] + DB[1][y]).denominator != 1 for x, y in zip(CA, CB)):
                continue
            if _glued_modules(DA, DB, TA, TB, n) == want:
                found.append((CA, TA, CB, TB))
    return DA, DB, found


def verify(index, n=16):
    """{"candidate", "identified", "type", "pairs"}: the gluings of the two factors of GLUINGS[index] whose characters are the
    candidate's; "pairs" lists the weights of the objects glued."""
    from .. import data
    DA, DB, found = _gluings(index, n)
    ok = bool(found) and DA[0] + DB[0] == F(data.candidate(index)["c"])
    return {"candidate": index, "identified": ok, "type": {2: "Fibonacci", 3: "Ising"}[len(found[0][0])] if found else None,
            "pairs": [[(str(DA[1][x]), str(DB[1][y])) for x, y in zip(CA, CB)] for CA, _, CB, _ in found]}


def _closed(N, Q):
    return all(not N[a][b][c] or c in Q for a in Q for b in Q for c in range(len(N)))


def glued_datum(index, n=16):
    """The datum of the glued algebra of GLUINGS[index], exactly, and its match with the candidate's record.  For every gluing whose
    characters are the candidate's (`_gluings`): the centralizers QA, QB of the glued parts (the objects i with C_0 x i = i in the
    tables of `subcategories`), closed under the fusion rules of A and of B; their Deligne product ({"h", "fusion"}, weights added,
    fusion coefficients multiplied: the category of the glued algebra by (I4)(a)); and a bijection with the simple objects of the
    record that preserves twists and fusion rules (`modular.record_bijection`).  Returns {"record", "c", "pairs": [{"glued_A",
    "glued_B", "centralizers", "closed", "bijection"}], "ok"}; "ok" when there is a gluing, the central charges agree and every
    gluing found lies on the record."""
    from .. import data
    cand = data.candidate(index)
    DA, DB, found = _gluings(index, n)
    pairs = []
    for CA, TA, CB, TB in found:
        QA, QB = TA[0], TB[0]
        V = modular.deligne({"h": [DA[1][a] for a in QA], "fusion": [[[DA[3][a][b][c] for c in QA] for b in QA] for a in QA]},
                            {"h": [DB[1][a] for a in QB], "fusion": [[[DB[3][a][b][c] for c in QB] for b in QB] for a in QB]})
        pi = modular.record_bijection(V, cand["atlas_id"])
        pairs.append({"glued_A": [str(DA[1][x]) for x in CA], "glued_B": [str(DB[1][y]) for y in CB],
                      "centralizers": [len(QA), len(QB)], "closed": _closed(DA[3], QA) and _closed(DB[3], QB),
                      "bijection": list(pi) if pi is not None else None})
    ok = bool(pairs) and DA[0] + DB[0] == F(cand["c"]) and all(p["closed"] and p["bijection"] is not None for p in pairs)
    return {"record": cand["atlas_id"], "c": str(DA[0] + DB[0]), "pairs": pairs, "ok": ok}
