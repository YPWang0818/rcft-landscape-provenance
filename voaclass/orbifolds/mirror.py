"""Mirror extensions (kind "mirror_extension").

A vertex operator algebra W contains H (x) C as a dual pair (C = Com_W(H), H = Com_W(C)), H a product of affine vertex
operator algebras, and H has a conformal extension E (same central charge), a single affine block here, whose
modules restrict to H as  E_f = sum_{eta in M_f} m_{f, eta} H(eta).  The mirror extension theorem (Xu, Mirror
extensions of local nets; Dong-Jiao-Xu, Mirror extensions of vertex operator algebras; Lin, Mirror extensions of
rational vertex operator algebras) states that

    C^e = sum_{eta in M_0} m_{0, eta} C_eta

is a vertex operator algebra, C_eta the multiplicity space of H(eta) in W, with Rep(C^e) braid-reversed to the
modules of E glued to it; and then

    V = sum_f E_f (x) C^e_f,                chi(V_w) = sum_f chi(E_f) sum_{eta in M_f} m_{f, eta} b_{w, eta}(q)

is a strongly rational vertex operator algebra with the module category of W: one module V_w per W-module w, with
b_{w, eta} the branching function of w into H(eta) (the graded dimension of the space of H-highest-weight vectors of
weight eta, divided by q^(h_eta)).

Two sources of the branching functions are implemented:

  {"type": "affine", "big": key, "sub": [{"series", "n", "level", "coroots"}]}
        W = L_g(k) and H the affine subalgebra with the given simple coroots (linear forms on the Dynkin labels of
        g): the weight multiplicities of L_g(k, lambda) (voaclass.orbifolds.refined), projected to the weights of H
        and multiplied by the Weyl-Kac denominator of H (voaclass.orbifolds.commutant.branch).
  {"type": "su2_diagonal", "blocks": [...], "generators": [...], "diagonal": [i, j]}
        W = Ex_G(blocks) with the two A_1 blocks i, j combined diagonally and the other blocks spectators,
        H = (spectators) x L_sl2(k_i + k_j): the product of the two A_1 characters refined by the diagonal Cartan
        subalgebra, multiplied by the denominator of A_1.  For an extension W the commutant of C in W is the extension
        H^e of H by the image of G, the modules of E are sums over G-orbits of H-modules (checked: `check_rule`), and
        the multiplicity space of an H^e-module in w = (G-orbit of o) is the sum over the orbit, so that
        sum_{eta in M_f} b_{o, eta} for ONE representative o is the character of C^e_f in w.  An H-module fixed by
        G splits into |Stab| modules of H^e whose multiplicity spaces are exchanged by the automorphism of W dual to
        G, hence have equal characters b_{o, eta}.

The decomposition of E into H-modules ("extension": {"parent", "children", "currents"}) is found from the characters:
for every module of E the unique non-negative integral combination of products of characters of the children that
reproduces its character to 25 terms (`decompose`); "currents" = [[J_E, [J_children]]] restricts the candidates to
those whose monodromy charge with the simple current J_children equals that of the module of E with J_E, which
separates modules of H with equal characters (complex conjugates).  The result is then verified as an identity of
q-series to 30 terms.

What is not established by the computation: that H (x) C is a dual pair in W with the stated branching (it is used,
not proved), the hypotheses of the mirror extension theorem, and the choice between conjugate modules beyond the
monodromy charges.  What is checked: the conformal embedding as a character identity, equality of central charges,
integrality of the weights within each module, non-negativity of all multiplicities, and (for an extension W) the
invariance of the decomposition under the currents.
"""
import itertools
from fractions import Fraction as F

import flint

from . import blocks as bl
from . import commutant as cm
from . import refined as rf


def _shifted(ser, d, n):
    return ([0] * d + list(ser))[:n]


def decompose(parent, children, currents=(), depth=24, check=30):
    """The branching of the modules of the block `parent` under the conformal subalgebra prod `children`:
    {parent label: {tuple of children labels: multiplicity}}.

    For each module mu of the parent, the candidates are the products of modules of the children with weight
    h - h_mu in {0, ..., depth / 2} and (for each pair (J_parent, J_children) of `currents`) the same monodromy charge
    as mu; candidates with equal characters form one unknown.  The system "sum of candidate characters = character of
    mu" on depth + 1 coefficients must have a unique solution, integral and non-negative; an unknown shared by several
    candidates is split equally among them (it must be divisible).  The resulting identity is then checked on `check`
    coefficients.  Raises ValueError when any of this fails."""
    children = tuple(children)
    n = depth + 1
    max_offset = depth // 2
    P = bl.block(parent)
    clabs = list(itertools.product(*[bl.block(k).labels() for k in children]))
    ch_h = {c: bl.weight(children, c) for c in clabs}
    currents = [(bl.label(jp), tuple(bl.label(j) for j in jc)) for jp, jc in currents]

    def charge_children(Jc, c):
        return sum((bl.block(k).monodromy(j, l) for k, j, l in zip(children, Jc, c)), F(0)) % 1
    table = {}
    for mu in P.labels():
        h_mu = P.h(mu)
        target = P.series(mu, n)
        classes = {}
        for c in clabs:
            d = ch_h[c] - h_mu
            if d.denominator != 1 or not 0 <= d <= max_offset:
                continue
            if any(charge_children(Jc, c) != P.monodromy(Jp, mu) for Jp, Jc in currents):
                continue
            ser = bl.product_series(children, c, n - int(d))
            classes.setdefault(tuple(_shifted(ser, int(d), n)), []).append(c)
        cols = list(classes)
        if not cols:
            raise ValueError(f"{parent}: no candidates for the module {mu}")
        A = flint.fmpq_mat(n, len(cols) + 1)
        for j, col in enumerate(cols):
            for i in range(n):
                A[i, j] = col[i]
        for i in range(n):
            A[i, len(cols)] = target[i]
        R, rank = A.rref()
        pivots = [next(j for j in range(len(cols) + 1) if R[i, j] != 0) for i in range(rank)]
        if len(cols) in pivots:
            raise ValueError(f"{parent}: the module {mu} is not a combination of modules of the subalgebra")
        if rank < len(cols):
            raise ValueError(f"{parent}: the decomposition of {mu} is not determined at this depth")
        sol = {pivots[i]: R[i, len(cols)] for i in range(rank)}
        rhs = {}
        for j, col in enumerate(cols):
            x = sol.get(j, 0)
            if x.q != 1 or x < 0:
                raise ValueError(f"{parent}: multiplicity {x} in the decomposition of {mu}")
            x = int(x.p)
            if not x:
                continue
            cls = classes[col]
            if x % len(cls):
                raise ValueError(f"{parent}: {x} copies of the modules {cls} with equal characters in {mu}")
            for lab in cls:
                rhs[lab] = x // len(cls)
        table[mu] = rhs
    # the identity of q-series, to `check` terms
    for mu, rhs in table.items():
        tot = [0] * check
        for c, m in rhs.items():
            d = int(ch_h[c] - P.h(mu))
            if d < check:
                for t, x in enumerate(bl.product_series(children, c, check - d)):
                    tot[t + d] += m * x
        if tot != P.series(mu, check):
            raise ValueError(f"{parent}: the decomposition of {mu} fails as an identity of q-series")
    return table


class AffineSource:
    """W = L_g(k) and H = prod sub (simple coroots as forms on the Dynkin labels of g)."""

    def __init__(self, big, sub):
        self.big = bl.block(big)
        self.sub = cm.factors(sub)
        self.children = [cm.factor_key(s, r, lev) for s, r, lev, _ in self.sub]
        self.c = self.big.c

    def labels(self):
        """The modules of W."""
        return self.big.labels()

    def weight(self, w):
        return self.big.h(w)

    def branching(self, w, depth):
        """{eta: {L_0 of the highest-weight vectors: multiplicity}} of the module w, complete for L_0 <= h_w + depth."""
        b = self.big
        chi = rf.weight_multiplicities(b.type, b.n, b.k, w, int(depth))
        h0 = b.h(w)
        return {eta: {h0 + g: c for g, c in acc.items()} for eta, acc in cm.branch(chi, self.sub, depth).items()}

    def check_rule(self, table):
        pass


class DiagonalSource:
    """W = Ex_G(blocks) with the two A_1 blocks `diagonal` combined diagonally: H = (other blocks) x L_sl2(k_i + k_j)"""

    def __init__(self, blocks, generators, diagonal):
        self.blocks = list(blocks)
        self.gens = [tuple(bl.label(l) for l in g) for g in generators]
        self.i, self.j = diagonal
        for t in diagonal:
            if not self.blocks[t].startswith("A1,"):
                raise ValueError("the diagonal blocks must be of type A1")
        self.ka, self.kb = (bl.block(self.blocks[t]).k for t in diagonal)
        self.spect = [t for t in range(len(self.blocks)) if t not in diagonal]
        self.children = [self.blocks[t] for t in self.spect] + [f"A1,{self.ka + self.kb}"]
        self.c = sum((bl.block(b).c for b in self.blocks), F(0))
        mods = bl.extension_modules(self.blocks, self.gens)
        if any(m["stab"] != 1 for m in mods):
            raise NotImplementedError("the extension W has fixed points")
        self._mods = [tuple(m["orbit"][0]) for m in mods]
        # the image of each current on the labels of H: the spectator components, and the current of the diagonal
        # sl2 when both diagonal components are the non-trivial currents
        self.images = []
        for g in self.gens:
            a, b = g[self.i][0], g[self.j][0]
            if (a, b) == (0, 0):
                flip = False
            elif (a, b) == (self.ka, self.kb):
                flip = True
            else:
                raise NotImplementedError("a current acting on only one of the diagonal blocks")
            self.images.append((tuple(g[t] for t in self.spect), flip))

    def labels(self):
        """One representative (a tuple of labels of the blocks) per module of W."""
        return list(self._mods)

    def weight(self, w):
        return bl.weight(self.blocks, w)

    def branching(self, w, depth):
        """{eta: {L_0: multiplicity}} of the component w of a W-module under H, complete for L_0 <= h_w + depth."""
        depth = int(depth)
        a, b = w[self.i][0], w[self.j][0]
        B = max(rf.min_base("A", 1, self.ka, (1,), depth), rf.min_base("A", 1, self.kb, (1,), depth)) \
            + 2 * (rf.weight_bound("A", 1, self.ka, (1,), depth) + rf.weight_bound("A", 1, self.kb, (1,), depth))
        prod = rf.affine_encoded("A", 1, self.ka, (a,), (1,), depth, B) * \
            rf.affine_encoded("A", 1, self.kb, (b,), (1,), depth, B)
        levels = [{(e,): c for e, c in d.items()} for d in prod.levels()]
        cs = cm.branch(levels, [("A", 1, self.ka + self.kb, [[F(1)]])], depth)
        h0 = self.weight(w)
        sp = tuple(w[t] for t in self.spect)
        return {sp + eta: {h0 + t: m for t, m in acc.items()} for eta, acc in cs.items()}

    def check_rule(self, table):
        """The decomposition of every module of E must be invariant under the image of G on the labels of H."""
        k = self.ka + self.kb
        sblocks = [bl.block(self.blocks[t]) for t in self.spect]
        for sp, flip in self.images:
            for f, row in table.items():
                img = {}
                for eta, m in row.items():
                    e2 = tuple(b.act(J, l) for b, J, l in zip(sblocks, sp, eta[:-1]))
                    nu = eta[-1][0]
                    img[e2 + (((k - nu) if flip else nu,),)] = m
                if img != row:
                    raise NotImplementedError(f"the module {f} of the extension is not invariant under the currents")


def modules(source, parent, table, n):
    """[(h, [a_0..a_{n-1}], w)] of the mirror extension V = sum_f E_f (x) C^e_f: for every module w of the source,
    chi(V_w) = sum_f chi(E_f) sum_eta table[f][eta] b_{w, eta}; E = the block `parent`, table = its decomposition
    into modules of H = prod source.children."""
    E = bl.block(parent)
    children = source.children
    if sum((bl.block(k).c for k in children), F(0)) != E.c:
        raise ValueError("the extension is not conformal")
    source.check_rule(table)
    hmax = max(bl.weight(children, eta) for row in table.values() for eta in row)
    out = []
    for w in source.labels():
        hw = source.weight(w)
        depth = n + 6
        for _ in range(8):
            b = source.branching(w, depth)
            pieces = []
            for f, row in table.items():
                for eta, m in row.items():
                    for X, mult in b.get(tuple(eta), {}).items():
                        pieces.append((E.h(f) + X - bl.weight(children, eta), m * mult, f))
            if not pieces:
                raise ArithmeticError(f"the module {w} meets no module of the extension")
            h0 = min(p[0] for p in pieces)
            need = h0 - hw + n - 1 + hmax
            if need <= depth:
                break
            depth = int(need) + 1
        else:
            raise ArithmeticError(f"the depth was not reached for {w}")
        ser = [0] * n
        for h, m, f in pieces:
            sh = h - h0
            if sh.denominator != 1:
                raise ArithmeticError(f"the weights of the module {w} differ by non-integers")
            sh = int(sh)
            if sh < n:
                es = E.series(f, n - sh)
                for t in range(n - sh):
                    ser[sh + t] += m * es[t]
        out.append((h0, ser, w))
    return out


_DECOMPOSITIONS = {}


def mirror_extension(spec, n):
    """[(h, [a_0..a_{n-1}])] for the spec {"source": {...}, "extension": {"parent", "children", "currents"}} (see the
    module docstring)."""
    src, ext = spec["source"], spec["extension"]
    if src["type"] == "affine":
        source = AffineSource(src["big"], src["sub"])
    elif src["type"] == "su2_diagonal":
        source = DiagonalSource(src["blocks"], src.get("generators", []), tuple(src["diagonal"]))
    else:
        raise ValueError(f"unknown source of branching functions: {src.get('type')}")
    if [bl.block(k).key for k in ext["children"]] != [bl.block(k).key for k in source.children]:
        raise ValueError(f"the extension decomposes into {ext['children']}, the source into {source.children}")
    key = repr(ext)
    if key not in _DECOMPOSITIONS:
        _DECOMPOSITIONS[key] = decompose(ext["parent"], ext["children"], ext.get("currents", ()))
    return [(h, ser) for h, ser, _ in modules(source, ext["parent"], _DECOMPOSITIONS[key], n)]
