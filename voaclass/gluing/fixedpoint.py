"""Fixed points of the simple-current group: which rows of a candidate can share a multiplicity space.

When a label lambda of the partner W = Ex_G(g^) has a stabilizer of order s in G, the multiplicity space B_lambda of
the host is the sum of s irreducible modules of the commutant V, and the characters only give the sum.  The
weight-one Lie algebra V_1 (the centralizer of the embedded algebra in the weight-one Lie algebra of the host)
decides more: every module of V is a V_1-module, so the lowest L_0-eigenspace U of B_lambda is a V_1-module that
splits into the lowest spaces of the s modules.  If T is a Cartan subalgebra of V_1, the weights of every
V_1-submodule of U are invariant under the Weyl group of V_1, i.e. under the reflections in the roots of V_1.  So the
non-zero weights of U fall into Weyl orbits, each of which lies in a single module: a module whose lowest space is
smaller than an orbit it would have to contain is impossible.

To compute T-weights one needs a torus T of the host commuting with the embedded algebra, which the Cartan datum
alone does not give.  It is obtained here for an embedding into e8 + e8 one of whose copies contains only sl2
pieces s_1 (and possibly s_2), as follows.

  (a) If Pi is a set of roots of e8 with (beta, h) = 2 for all beta in Pi, (beta, beta') <= 0 for beta != beta' and
      h = sum c_beta beta, then e = sum e_beta, f = sum c_beta f_beta, h is an sl2-triple (no difference of two roots
      of Pi is a root, so [e_beta, f_beta'] = 0 for beta != beta').  It commutes with every element of the Cartan
      subalgebra orthogonal to Pi and with the root vectors of the roots orthogonal to Pi.
  (b) Kostant: two sl2-triples of a reductive Lie algebra with the same neutral element h are conjugate under the
      centralizer of h in the adjoint group (see `e8.sl2_triple_exists` for the argument).  So s_1 may be taken to
      be the triple of (a) for a set Pi_1 with neutral element h_1.
  (c) T'' = Pi_1^perp is a torus in the centralizer c(s_1); it is a Cartan subalgebra of c(s_1) when its zero weight
      space in c(s_1) is T'' itself, which is read off from the T''-graded dimension of c(s_1) = (B_0 of V_E8 under
      s_1 at L_0 = 1).  Then the neutral element of s_2, a semisimple element of c(s_1), is conjugate under the
      centralizer of s_1 to an element u of T'', and (h_1, u) is a Cartan datum of the embedding: it lies in the
      W(E8)-orbit of the given datum.  There are finitely many such u.
  (d) For each such u, by (b) in c(s_1), s_2 may be taken to be the triple of (a) for a set Pi_2 of roots orthogonal
      to Pi_1 with neutral element u.  The torus T_u = (Pi_1 u Pi_2)^perp commutes with s_1 and s_2.

Hence every embedding with the given Cartan datum is conjugate to one of finitely many explicit ones, each with an
explicit torus T_u in its centralizer.  For each u the T_u-graded multiplicity spaces are computed exactly; T_u is a
Cartan subalgebra of V_1 when the zero weight of V_1 has multiplicity rank T_u, and the test of the first paragraph
is applied.  The candidate is excluded for this Cartan datum when the test fails for every u.

Cited: Kostant's conjugacy theorem (b) and the reductivity of centralizers of reductive subalgebras.  Everything else
is computed; when a step cannot be carried out the result is "undecided" and nothing is excluded.
"""
from fractions import Fraction as F

import numpy as np

from . import analysis, commutant, e8


def principal_system(h2, allowed=None, max_size=8):
    """A set Pi of roots as in (a) of the module docstring for the vector h (doubled coordinates), chosen among the
    roots `allowed` (all roots of E8 by default) with as few roots as possible: (rows of Pi, coefficients c), or None
    when there is none."""
    h2 = np.asarray(h2, dtype=np.int64)
    R = e8.roots() if allowed is None else np.asarray(allowed, dtype=np.int64).reshape(-1, 8)
    R = R[(R @ h2) == 8]                                  # (beta, h) = 2
    if len(R) == 0:
        return None
    G = (R @ R.T) // 4
    found = []

    def test(idx):
        from flint import fmpq_mat
        k = len(idx)
        try:
            c = fmpq_mat(k, k, [int(G[i, j]) for i in idx for j in idx]).solve(fmpq_mat(k, 1, [2] * k))
        except ZeroDivisionError:
            return None
        c = [F(int(c[i, 0].p), int(c[i, 0].q)) for i in range(k)]
        B = R[idx]
        if all(sum(c[i] * int(B[i, t]) for i in range(k)) == int(h2[t]) for t in range(8)):
            return c
        return None

    def rec(idx, start, size):
        if len(idx) == size:
            c = test(idx)
            if c is not None:
                found.append((R[idx].copy(), c))
                return True
            return False
        for t in range(start, len(R)):
            if all(G[t, s] <= 0 for s in idx):
                if rec(idx + [t], t + 1, size):
                    return True
        return False
    for size in range(1, max_size + 1):                   # the smallest set: the largest commuting torus
        if rec([], 0, size):
            break
    return found[0] if found else None


def orthogonal_lattice(vectors2):
    """A basis (doubled coordinates) of the vectors of E8 orthogonal to the given ones."""
    V = np.asarray(vectors2, dtype=np.int64).reshape(-1, 8)
    M = (e8.SIMPLE2 @ V.T) // 4
    return commutant._integer_kernel(M) @ e8.SIMPLE2


def _key(vs):
    return tuple(tuple(int(x) for x in v) for v in e8.canonical(vs))


def weyl_orbits(weights, roots, gram):
    """The multiset `weights` ({charge tuple: multiplicity}, zero excluded) as a list of orbits (each a set of
    charges) of the group generated by the reflections in `roots`; charges are the pairings with a basis of the
    torus with Gram matrix `gram`.  Raises ArithmeticError when the multiset is not invariant."""
    import sympy
    k = len(gram)
    Gi = sympy.Matrix(k, k, lambda i, j: sympy.Rational(gram[i][j].numerator, gram[i][j].denominator)).inv()
    Gi = [[F(int(Gi[i, j].p), int(Gi[i, j].q)) for j in range(k)] for i in range(k)]

    def ip(a, b):
        return sum(a[i] * Gi[i][j] * b[j] for i in range(k) for j in range(k))

    def reflect(m, al):
        co = 2 * ip(m, al) / ip(al, al)
        return tuple(F(m[i]) - co * al[i] for i in range(k))
    left = {tuple(F(x) for x in w): m for w, m in weights.items() if any(w)}
    roots = [tuple(F(x) for x in al) for al in roots]
    orbits = []
    while left:
        w0 = next(iter(left))
        orb, frontier = {w0}, [w0]
        while frontier:
            nxt = []
            for m in frontier:
                for al in roots:
                    r = reflect(m, al)
                    if r not in orb:
                        orb.add(r)
                        nxt.append(r)
            frontier = nxt
        for w in orb:
            if left.get(w, 0) < 1:
                raise ArithmeticError("weights not invariant under the Weyl group")
            left[w] -= 1
            if not left[w]:
                del left[w]
        orbits.append(orb)
    return orbits


def _pack(sizes, bins):
    """Can items of the given sizes be put into bins of the given capacities?"""
    sizes = sorted(sizes, reverse=True)

    def rec(i, cap):
        if i == len(sizes):
            return True
        tried = set()
        for b in range(len(cap)):
            if cap[b] >= sizes[i] and cap[b] not in tried:
                tried.add(cap[b])
                cap[b] -= sizes[i]
                if rec(i + 1, cap):
                    return True
                cap[b] += sizes[i]
        return False
    return rec(0, list(bins))


def _unflat(prt, flat):
    out, o = [], 0
    for r in commutant.ranks(prt.targets):
        out.append(tuple(flat[o:o + r]))
        o += r
    return tuple(out)


def decide(engine, prt, emb, rows, N):
    """For an embedding into e8 + e8 whose modules agree with the candidate up to the splitting of the fixed points:
    {"status": "excluded" | "consistent" | "undecided", "reason", ...} by the test of the module docstring."""
    if emb["host"] != "E8+E8":
        return {"status": "undecided", "reason": "only embeddings into e8 + e8 are treated"}
    side = None
    for s in "ab":
        ps = emb[s]
        if 1 <= len(ps) <= 2 and all(engine.targets[f][0] == "A" and engine.targets[f][1] == 1 for f in ps):
            side = s
            break
    if side is None:
        return {"status": "undecided", "reason": "no copy of e8 containing only one or two sl2 pieces"}
    off = 0 if side == "a" else 8
    order = sorted(emb[side], key=lambda f: -emb[side][f][0])
    f1 = order[0]
    i1, h1 = emb[side][f1][0], emb[side][f1][1][0]
    P1 = principal_system(h1)
    if P1 is None:
        return {"status": "undecided", "reason": "the neutral element of the first sl2 is not of the form (a)"}
    Pi1 = P1[0]
    T2 = orthogonal_lattice(Pi1)
    # (c): T'' is a Cartan subalgebra of the centralizer of s_1
    B1 = commutant.e8_modules([("A", 1, i1)], [h1[None, :]], 1, flavour=T2)
    cent = {ch: ser[1] for ch, ser in B1.get((0,), {}).items() if ser[1]}
    if cent.get((0,) * len(T2), 0) != len(T2):
        return {"status": "undecided", "reason": "Pi_1^perp is not a Cartan subalgebra of the centralizer of s_1"}
    if len(order) == 2:
        f2 = order[1]
        i2, h2 = emb[side][f2][0], emb[side][f2][1][0]
        V = e8.vectors_of_norm(2 * i2)
        V = V[np.all((V @ Pi1.T) == 0, axis=1)]
        want = _key([h1, h2])
        us = [u for u in V if _key([h1, u]) == want]
        if not us:
            return {"status": "excluded", "reason": "no embedding has this Cartan datum: no conjugate of the second "
                    "neutral element lies in the Cartan subalgebra of the centralizer of the first sl2"}
    else:
        f2, us = None, [None]
    record = []
    B0 = engine.spaces(emb, N)
    for u in us:
        Pi = Pi1
        new = dict(emb)
        if u is not None:
            ok_roots = e8.roots()[np.all((e8.roots() @ Pi1.T) == 0, axis=1)]
            P2 = principal_system(u, allowed=ok_roots)
            if P2 is None:
                return {"status": "undecided", "reason": "a neutral element of the second sl2 is not of the form (a)"}
            Pi = np.concatenate([Pi1, P2[0]])
            ps = dict(emb[side])
            ps[f2] = (i2, np.array(u, dtype=np.int64)[None, :])
            new[side] = ps
        T = orthogonal_lattice(Pi)
        k = len(T)
        if k == 0:
            return {"status": "undecided", "reason": "no torus commuting with the explicit embedding"}
        fl = np.zeros((k, 16), dtype=np.int64)
        fl[:, off:off + 8] = T
        Bf = engine.spaces(new, N, flavour=fl)
        Bsum = {lab: [sum(col) for col in zip(*by.values())] for lab, by in Bf.items()}
        if {l: s for l, s in Bsum.items() if any(s)} != {l: s for l, s in B0.items() if any(s)}:
            raise ArithmeticError("conjugate Cartan data with different multiplicity spaces")
        mods = analysis.modules(prt, Bsum, N)
        zero = (0,) * k
        vac = tuple([0] * len(next(iter(Bf))))
        v1 = {ch: ser[1] for ch, ser in Bf[vac].items() if ser[1]}
        if v1.get(zero, 0) != k or any(m != 1 for ch, m in v1.items() if ch != zero):
            return {"status": "undecided", "reason": "the torus is not a Cartan subalgebra of V_1"}
        roots = [ch for ch in v1 if ch != zero]
        gram = [[F(int(T[a] @ T[b]), 4) for b in range(k)] for a in range(k)]
        orbit_sizes = {}
        for m in mods:
            if m["stabilizer"] == 1:
                continue
            h0 = analysis.lowest_weight(m)
            if h0 is None:
                continue
            lam = tuple(min(m["orbit"], key=lambda l: (prt.h(_unflat(prt, l)), l)))
            g0 = h0 + m["h_lambda"]
            assert g0.denominator == 1
            low = {ch: ser[int(g0)] for ch, ser in Bf[lam].items() if ser[int(g0)]}
            orbit_sizes[id(m)] = (h0, sum(low.values()), sorted(len(o) for o in weyl_orbits(low, roots, gram)))

        def split_ok(m, rws):
            if id(m) not in orbit_sizes:
                return True
            h0, dim, sizes = orbit_sizes[id(m)]
            bins = [rows[r][1][0] for r in rws if rows[r][0] == h0]
            return _pack(sizes, bins)
        assign = analysis.match(mods, rows, split_ok)
        rec = {"rank_of_V_1": k, "roots_of_V_1": len(roots), "dim_V_1": sum(v1.values()),
               "fixed_points": [{"h": str(h0), "dim_lowest_space": dim, "weyl_orbits_of_nonzero_weights": sz}
                                for h0, dim, sz in orbit_sizes.values()],
               "candidate_possible": assign is not None, "number_of_u": 1}
        same = [r for r in record if {**r, "number_of_u": 1} == rec]
        if same:
            same[0]["number_of_u"] += 1
        else:
            record.append(rec)
        if assign is not None:
            return {"status": "consistent", "explicit_embeddings": record,
                    "reason": "the splitting of the candidate is compatible with the weights of V_1"}
    fp = record[0]["fixed_points"]
    return {"status": "excluded", "explicit_embeddings": record,
            "reason": "every embedding with this Cartan datum is conjugate to one of %d explicit ones; V_1 has rank %d "
                      "and %d roots, and the lowest spaces of the fixed points (%s) contain Weyl orbits of non-zero "
                      "weights that do not fit into the rows the candidate assigns to them"
                      % (len(us), record[0]["rank_of_V_1"], record[0]["roots_of_V_1"],
                         "; ".join("h = %s: dimension %d, orbits %s" % (x["h"], x["dim_lowest_space"],
                                                                         x["weyl_orbits_of_nonzero_weights"]) for x in fp))}
