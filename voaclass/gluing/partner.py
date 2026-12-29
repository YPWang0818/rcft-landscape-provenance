"""The partner W of the gluing principle and the proof that it realizes the conjugate modular datum.

W = Ex_G(L_{g_1}(k_1) (x) ... (x) L_{g_m}(k_m)) is a simple-current extension of a tensor product of affine vertex
operator algebras ("blocks") by a group G of simple currents of integral conformal weight.  This module computes

  * the modular data of the blocks: conformal weights (exact) and the Kac-Peterson matrix

        S_{lambda mu} = const * sum_{w in W} eps(w) exp(-2 pi i (w(lambda + rho), mu + rho) / (k + h^vee))

    in ball arithmetic (for a simply-laced algebra at level one the closed form exp(-2 pi i (lambda, mu)) / sqrt|P/Q|
    over the minuscule weights is used, which avoids the sum over the Weyl group of E7, and for B_n at level one the S
    matrix of the Ising model on 0, spinor, vector);
  * the modular data of the extension.  The group is the product of groups G_c acting on disjoint sets of blocks;
    a G_c that is not cyclic is extended one cyclic subgroup at a time (Ex_G = Ex_(G/H)(Ex_H), `Partner.category`).
    The modules are the G-orbits of the labels with trivial monodromy, an orbit with stabilizer of order
    s giving s modules.  Without fixed points S = |G| S_{ab}.  With fixed points the formula of Fuchs, Schellekens
    and Schweigert (Nucl. Phys. B 473 (1996) 323) is used,

        S_{(a, psi), (b, phi)} = |G| / (|G_a| |G_b|) sum_{g in G_a cap G_b} psi(g) conj(phi(g)) S^g_{ab},

    in the only case needed here: each cyclic step with exactly one fixed label f, fixed by the whole step, where the 1 x 1
    matrices S^g (g != 1) equal x = T_ff^{-3} (the solution of (S^g T^g)^3 = (S^g)^2, T_ff = exp(2 pi i (h_f - c/24))).
    The result is then tested: symmetric, unitary, S^2 a permutation matrix, (S T)^3 = S^2, and the Verlinde formula
    gives non-negative integers (each isolated by its ball);
  * the comparison with a modular datum X of the paper (`voaclass.data`): a bijection pi of the modules of W with the
    simple objects of X such that h_W(i) + h_X(pi i) is an integer and the fusion coefficients agree,
    N^W_{ij}^k = N^X_{pi i, pi j}^{pi k}.  These are exact statements about integers and rational numbers; since the
    S matrix of a modular tensor category is determined by its fusion rules and twists (the balancing equation),
    they say that the modular data of W are the complex conjugates of those of X.  The search for pi uses
    S_W = conj(S_X) numerically; the certificate does not.

What is cited rather than computed: the Kac-Peterson formula, and for extensions with fixed points the
Fuchs-Schellekens-Schweigert formula with the fixed-point matrices described above.
"""
import itertools
from fractions import Fraction as F
from functools import lru_cache

from .. import affine, data
from .branching import cartan_matrix, signed_weyl_orbit

PREC = 256


def parse_block(key):
    """'A1,28' -> ('A', 1, 28), 'E7,1' -> ('E7', None, 1)."""
    name, k = key.split(",")
    if name in ("G2", "F4", "E6", "E7", "E8"):
        return (name, None, int(k))
    return (name[0], int(name[1:]), int(k))


def _root_of_unity(x):
    """exp(2 pi i x) for a Fraction x."""
    from flint import acb
    x = F(x) % 1
    return acb.exp_pi_i(acb(2 * x.numerator) / x.denominator)


@lru_cache(maxsize=None)
def block_data(key, kac_peterson=False):
    """{"labels", "h", "c", "S"} of the affine vertex operator algebra L_g(k): the integrable weights (Dynkin labels,
    the vacuum first), their conformal weights, the central charge and the Kac-Peterson S matrix (rows of acb).  For
    simply-laced algebras and B_n at level one a closed form is used unless kac_peterson is True."""
    from flint import acb, arb, ctx
    series, n, k = parse_block(key)
    rd = affine.root_data(series, n)
    r = rd.rank
    labels = sorted((tuple(l) for l in affine.level_weights(rd, k)), key=lambda l: (any(l), l))
    h = [affine.conformal_weight(rd, l, k) for l in labels]
    Q = [[rd.inner(rd.fund_weights[i], rd.fund_weights[j]) for j in range(r)] for i in range(r)]
    old = ctx.prec
    ctx.prec = PREC
    try:
        simply_laced = all(rd.gram[i][i] == 2 for i in range(r))
        if k == 1 and series == "B" and not kac_peterson:
            # B_n at level one: the modules 0, the spinor (0..0,1) and the vector (1,0..0) with the S matrix of the
            # Ising model (which avoids the sum over the Weyl group of B_n, of order 2^n n!)
            spin, vec = (0,) * (r - 1) + (1,), (1,) + (0,) * (r - 1)
            assert labels == [(0,) * r, spin, vec]
            r2 = acb(1) / acb(2).sqrt()
            half = acb(1) / 2
            S = [[half, r2, half], [r2, acb(0), -r2], [half, -r2, half]]
        elif k == 1 and simply_laced:
            def ipw(a, b):
                return sum(a[i] * Q[i][j] * b[j] for i in range(r) for j in range(r))
            norm = arb(len(labels)).sqrt()
            S = [[_root_of_unity(-ipw(a, b)) / norm for b in labels] for a in labels]
        else:
            A = cartan_matrix(rd)
            m = k + rd.h_dual
            orbs = [signed_weyl_orbit(A, tuple(x + 1 for x in l)) for l in labels]
            S = []
            for a in range(len(labels)):
                row = []
                for b in range(len(labels)):
                    sh = [x + 1 for x in labels[b]]
                    tot = acb(0)
                    for p, e in orbs[a].items():
                        ph = sum(p[i] * Q[i][j] * sh[j] for i in range(r) for j in range(r)) / m
                        tot += e * _root_of_unity(-ph)
                    row.append(tot)
                S.append(row)
            nrm = sum((abs(S[a][0]) ** 2 for a in range(len(labels))), arb(0)).sqrt()
            phase = S[0][0] / abs(S[0][0])
            S = [[z / (nrm * phase) for z in row] for row in S]
        return {"labels": labels, "h": h, "c": affine.central_charge(rd, k), "S": S}
    finally:
        ctx.prec = old


def _integer(z, what):
    """The unique integer in the ball z (a real part with zero imaginary part)."""
    re, im = z.real, z.imag
    n = re.unique_fmpz()
    if n is None or not im.contains(0) or float(re.rad()) > 1e-20 or float(im.rad()) > 1e-20:
        raise ArithmeticError(f"{what}: not an isolated integer")
    return int(n)


def verlinde(S, rows=None):
    """N[a][b][c] = sum_x S_ax S_bx conj(S_cx) / S_0x as integers certified by the balls (a in `rows`)."""
    from flint import acb, ctx
    old = ctx.prec
    ctx.prec = PREC
    try:
        n = len(S)
        rows = range(n) if rows is None else rows
        out = {}
        inv0 = [1 / S[0][x] for x in range(n)]
        conj = [[S[c][x].conjugate() for x in range(n)] for c in range(n)]
        for a in rows:
            pa = [S[a][x] * inv0[x] for x in range(n)]
            out[a] = [[_integer(sum((pa[x] * S[b][x] * conj[c][x] for x in range(n)), acb(0)), "Verlinde")
                       for c in range(n)] for b in range(n)]
        return out
    finally:
        ctx.prec = old


class Category:
    """Modular data of a rational vertex operator algebra: labels, conformal weights h (Fractions), central charge c
    and S (rows of acb)."""

    def __init__(self, labels, h, c, S):
        self.labels, self.h, self.c, self.S = list(labels), list(h), F(c), S
        self.index = {l: i for i, l in enumerate(self.labels)}

    def __len__(self):
        return len(self.labels)


def tensor(cats):
    """The tensor product: labels are the tuples of labels, h and c add, S is the Kronecker product."""
    from flint import acb, ctx
    old = ctx.prec
    ctx.prec = PREC
    try:
        labels = [tuple(t) for t in itertools.product(*[c.labels for c in cats])]
        idx = list(itertools.product(*[range(len(c)) for c in cats]))
        h = [sum((c.h[i] for c, i in zip(cats, t)), F(0)) for t in idx]
        S = []
        for ta in idx:
            row = []
            for tb in idx:
                z = acb(1)
                for c, i, j in zip(cats, ta, tb):
                    z *= c.S[i][j]
                row.append(z)
            S.append(row)
        return Category(labels, h, sum((c.c for c in cats), F(0)), S)
    finally:
        ctx.prec = old


def current_action(cat, j):
    """The permutation a -> J a of the labels by the simple current J = label number j (from the Verlinde formula;
    it is checked that J a is a single label for every a)."""
    N = verlinde(cat.S, rows=[j])[j]
    perm = []
    for a in range(len(cat)):
        img = [c for c in range(len(cat)) if N[a][c]]
        if len(img) != 1 or N[a][img[0]] != 1:
            raise ValueError("not a simple current")
        perm.append(img[0])
    return perm


def extend_cyclic(cat, j, perm=None):
    """The extension of `cat` by the cyclic group generated by the simple current number j (integral conformal
    weight), as a Category whose labels are tuples (orbit as a sorted tuple of labels of cat, character number).
    See the module docstring for the cases covered and the tests applied."""
    from flint import acb, ctx
    if cat.h[j].denominator != 1:
        raise ValueError("the current has non-integral conformal weight")
    perm = current_action(cat, j) if perm is None else perm
    # the group: powers of J
    powers, cur = [list(range(len(cat)))], perm
    while cur != powers[0]:
        powers.append(cur)
        cur = [perm[a] for a in cur]
    n = len(powers)
    hJ = [cat.h[p[0]] for p in powers]
    local = [a for a in range(len(cat)) if all((hJ[t] + cat.h[a] - cat.h[powers[t][a]]).denominator == 1
                                                 for t in range(n))]
    orbits, seen = [], set()
    for a in local:
        if a in seen:
            continue
        orb = sorted({p[a] for p in powers})
        seen.update(orb)
        orbits.append(orb)
    fixed = [o for o in orbits if len(o) < n]
    if any(len(o) != 1 for o in fixed) or len(fixed) > 1 and not (n == 2 and len(fixed) == 2):
        raise NotImplementedError("fixed points other than a single label, or two labels of an order-two current")
    if len(fixed) == 2:
        return _extend_two_fixed(cat, orbits, [o[0] for o in fixed])
    old = ctx.prec
    ctx.prec = PREC
    try:
        labs = []
        for o in orbits:
            labs.extend([(tuple(cat.labels[a] for a in o), q) for q in range(n // len(o))])
        rep = {id(o): o[0] for o in orbits}
        om = [_root_of_unity(F(t, n)) for t in range(n)]
        x = None
        if fixed:
            f = fixed[0][0]
            x = _root_of_unity(-3 * (cat.h[f] - cat.c / 24))
        entries = []
        for o in orbits:
            for q in range(n // len(o)):
                entries.append((o[0], len(o) == 1 and n > 1, q))
        S = []
        for (a, fa, qa) in entries:
            row = []
            for (b, fb, qb) in entries:
                if fa and fb:
                    tot = cat.S[a][b]
                    for t in range(1, n):
                        tot += om[(t * (qa - qb)) % n] * x
                    row.append(tot / n)
                elif fa or fb:
                    row.append(cat.S[a][b])
                else:
                    row.append(n * cat.S[a][b])
            S.append(row)
        h = [min(cat.h[a] for a in o) for o in orbits for _ in range(n // len(o))]
        ext = Category(labs, h, cat.c, S)
        check_modular(ext)
        return ext
    finally:
        ctx.prec = old


def _extend_two_fixed(cat, orbits, fixed):
    """The extension by an order-two current J with exactly two fixed labels f1, f2.  The matrix S^J on the fixed points
    (Fuchs-Schellekens-Schweigert) is a symmetric unitary 2 x 2 matrix with (S^J T^J)^3 = (S^J)^2; it is searched among
    zeta / sqrt 2 [[1, s], [s, -s^2]] (s = +-1, +-i; zeta a root of unity of order dividing 96), the shape of the S
    matrix of a rank-two modular datum of dimension sqrt 2.  The candidates that pass these relations are each completed to
    the S matrix of the extension, S_(a, psi)(b, phi) = (S_ab + psi phi S^J_ab) / 2 on fixed points, and tested by
    `check_modular`.  Exactly one fusion tensor must survive (up to the order of the two modules of each fixed point);
    otherwise NotImplementedError."""
    from flint import acb, ctx
    import cmath
    old = ctx.prec
    ctx.prec = PREC
    try:
        labs, entries = [], []
        for o in orbits:
            k = 1 if len(o) == 2 else 2
            labs.extend([(tuple(cat.labels[a] for a in o), q) for q in range(k)])
            entries.extend([(o[0], len(o) == 1, q) for q in range(k)])
        h = [min(cat.h[a] for a in o) for o in orbits for _ in range(1 if len(o) == 2 else 2)]
        t = [cmath.exp(2j * cmath.pi * float(cat.h[f] - cat.c / 24)) for f in fixed]
        r2 = acb(1) / acb(2).sqrt()
        units = {1: acb(1), -1: acb(-1), 1j: acb(0, 1), -1j: acb(0, -1)}
        found = []
        for s in (1, -1, 1j, -1j):
            M = [[1, s], [s, -s * s]]
            for z in range(96):
                zeta = cmath.exp(2j * cmath.pi * z / 96)
                SJ = [[zeta * M[i][j] / 2 ** 0.5 for j in range(2)] for i in range(2)]
                ST = [[SJ[i][j] * t[j] for j in range(2)] for i in range(2)]
                P3 = [[sum(ST[i][k] * ST[k][m] for k in range(2)) for m in range(2)] for i in range(2)]
                P3 = [[sum(P3[i][k] * ST[k][m] for k in range(2)) for m in range(2)] for i in range(2)]
                S2 = [[sum(SJ[i][k] * SJ[k][m] for k in range(2)) for m in range(2)] for i in range(2)]
                if max(abs(P3[i][j] - S2[i][j]) for i in range(2) for j in range(2)) > 1e-9:
                    continue
                zb = _root_of_unity(F(z, 96)) * r2
                SJb = [[zb * units[1], zb * units[s]], [zb * units[s], zb * units[-s * s]]]
                pos = {f: i for i, f in enumerate(fixed)}
                S = []
                for (a, fa, qa) in entries:
                    row = []
                    for (b, fb, qb) in entries:
                        if fa and fb:
                            sign = 1 if qa == qb else -1
                            row.append((cat.S[a][b] + sign * SJb[pos[a]][pos[b]]) / 2)
                        elif fa or fb:
                            row.append(cat.S[a][b])
                        else:
                            row.append(2 * cat.S[a][b])
                    S.append(row)
                ext = Category(labs, h, cat.c, S)
                try:
                    N = check_modular(ext)
                except ArithmeticError:
                    continue
                found.append((ext, N))
        if not found:
            raise NotImplementedError("no matrix S^J of the searched shape passes the modular tests")
        # the fusion tensors, up to exchanging the two modules of each fixed point
        swaps = [i for i, e in enumerate(entries) if e[1] and e[2] == 0]

        def canon(N):
            n = len(entries)
            best = None
            for mask in range(2 ** len(swaps)):
                p = list(range(n))
                for b, i in enumerate(swaps):
                    if mask >> b & 1:
                        p[i], p[i + 1] = p[i + 1], p[i]
                key = tuple(N[p[a]][p[b]][p[c]] for a in range(n) for b in range(n) for c in range(n))
                best = key if best is None or key < best else best
            return best
        if len({canon(N) for _, N in found}) != 1:
            raise NotImplementedError("the searched matrices S^J give different fusion rules")
        return found[0][0]
    finally:
        ctx.prec = old


def check_modular(cat, tol=1e-40):
    """Raise unless S is symmetric and unitary, S^2 is a permutation matrix, (S T)^3 = S^2 and the Verlinde numbers
    are non-negative integers (ball arithmetic: every identity holds within the balls, of radius < tol)."""
    from flint import acb, acb_mat, ctx
    old = ctx.prec
    ctx.prec = PREC
    try:
        n = len(cat)
        S = acb_mat(n, n, [cat.S[a][b] for a in range(n) for b in range(n)])
        T = acb_mat(n, n, [(_root_of_unity(cat.h[a] - cat.c / 24) if a == b else acb(0))
                           for a in range(n) for b in range(n)])
        Sd = acb_mat(n, n, [cat.S[b][a].conjugate() for a in range(n) for b in range(n)])
        one = acb_mat(n, n, [int(a == b) for a in range(n) for b in range(n)])

        def zero(M, what):
            for a in range(n):
                for b in range(n):
                    z = M[a, b]
                    if not z.contains(0) or float(z.rad()) > tol:
                        raise ArithmeticError(f"extension: {what} fails")
        zero(S - S.transpose(), "symmetry of S")
        zero(S * Sd - one, "unitarity of S")
        S2 = S * S
        C = [[_integer(S2[a, b], "S^2") for b in range(n)] for a in range(n)]
        if any(sorted(row) != [0] * (n - 1) + [1] for row in C):
            raise ArithmeticError("extension: S^2 is not a permutation matrix")
        ST = S * T
        zero(ST * ST * ST - S2, "(ST)^3 = S^2")
        N = verlinde(cat.S)
        if any(x < 0 for a in N.values() for row in a for x in row):
            raise ArithmeticError("extension: negative Verlinde coefficient")
        return N
    finally:
        ctx.prec = old


class Partner:
    """W = Ex_G(blocks): the blocks, the current group, its action on the labels of the affine algebra, and the
    modules of W (orbits with stabilizers)."""

    def __init__(self, blocks, generators):
        self.blocks = list(blocks)
        self.targets = [parse_block(b) for b in self.blocks]
        self.data = [block_data(b) for b in self.blocks]
        self.c = sum((d["c"] for d in self.data), F(0))
        self.cats = [Category(d["labels"], d["h"], d["c"], d["S"]) for d in self.data]
        self.vacuum = tuple(d["labels"][0] for d in self.data)
        self.generators = [tuple(tuple(x) for x in g) for g in generators]
        # the action of the simple currents of every block that occur in a generator
        self._act = {}
        for g in self.generators:
            for b, lab in enumerate(g):
                if lab != self.vacuum[b] and (b, lab) not in self._act:
                    cat = self.cats[b]
                    p = current_action(cat, cat.index[lab])
                    self._act[(b, lab)] = {cat.labels[a]: cat.labels[p[a]] for a in range(len(cat))}
        # the group, as label tuples (the images of the vacuum)
        group, frontier = {self.vacuum}, [self.vacuum]
        while frontier:
            nxt = []
            for x in frontier:
                for g in self.generators:
                    y = self.act(g, x)
                    if y not in group:
                        group.add(y)
                        nxt.append(y)
            frontier = nxt
        self.group = sorted(group, key=lambda t: (t != self.vacuum, t))
        for g in self.group:                      # the action of every group element, by composition of generators
            for b, lab in enumerate(g):
                if lab != self.vacuum[b] and (b, lab) not in self._act:
                    cat = self.cats[b]
                    p = current_action(cat, cat.index[lab])
                    self._act[(b, lab)] = {cat.labels[a]: cat.labels[p[a]] for a in range(len(cat))}
        if any(self.h(g).denominator != 1 for g in self.group):
            raise ValueError("a current of non-integral conformal weight")

    def h(self, lam):
        """The conformal weight of the module L(lam_1) (x) ... (x) L(lam_m) of the affine algebra."""
        return sum((d["h"][c.index[l]] for d, c, l in zip(self.data, self.cats, lam)), F(0))

    def act(self, g, lam):
        """The fusion product of the simple current g with the label lam (both tuples of block labels)."""
        return tuple(l if j == self.vacuum[b] else self._act[(b, j)][l] for b, (j, l) in enumerate(zip(g, lam)))

    def labels(self):
        """Every label of the affine algebra: the tuples of integrable weights of the blocks."""
        return [tuple(t) for t in itertools.product(*[d["labels"] for d in self.data])]

    def is_local(self, lam):
        """Trivial monodromy with every current: h(J) + h(lam) - h(J lam) is an integer."""
        return all((self.h(g) + self.h(lam) - self.h(self.act(g, lam))).denominator == 1 for g in self.group)

    def orbits(self):
        """[(orbit as a sorted list of labels, order of the stabilizer)] over the local labels."""
        out, seen = [], set()
        for lam in self.labels():
            if lam in seen or not self.is_local(lam):
                continue
            orb = sorted({self.act(g, lam) for g in self.group})
            seen.update(orb)
            out.append((orb, len(self.group) // len(orb)))
        return out

    def components(self):
        """The finest partition of the blocks such that the current group is the product of its restrictions to the
        parts (every restriction, completed by the vacuum elsewhere, lies in the group):
        [(block numbers, the restricted group as label tuples)]."""
        m = len(self.blocks)
        group = set(self.group)

        def partitions(items):
            if not items:
                yield []
                return
            first, rest = items[0], items[1:]
            for part in partitions(rest):
                yield [[first]] + part
                for i in range(len(part)):
                    yield part[:i] + [[first] + part[i]] + part[i + 1:]

        def restricted(g, comp):
            return tuple(g[b] if b in comp else self.vacuum[b] for b in range(m))
        best = None
        for part in partitions(list(range(m))):
            if all(restricted(g, comp) in group for g in group for comp in part):
                if best is None or len(part) > len(best):
                    best = part
        comps = [sorted(c) for c in best]
        comps.sort()
        return [(comp, sorted({tuple(g[b] for b in comp) for g in group},
                              key=lambda t: (t != tuple(self.vacuum[b] for b in comp), t))) for comp in comps]

    def category(self):
        """The modular data of W (a Category; labels are tuples, one entry per component).  The current group of a
        component is extended one cyclic step at a time, Ex_G = Ex_(G/H)(Ex_H) for the cyclic subgroup H generated by
        a current of largest order modulo the subgroup reached so far, among these one with the fewest fixed points
        (one step when the group is cyclic).  The image of a current of G outside H in Ex_H is a simple current (its
        H-orbit is free); a non-cyclic group of one component occurs for partners with currents Z_2 x Z_2 acting on a
        D_n or A3 block.  On the tensor product of the blocks a current acts block by block."""
        parts = []
        for comp, proj in self.components():
            cat = tensor([self.cats[b] for b in comp])
            vac = proj[0]
            reached = {vac}                                # the subgroup extended so far, as label tuples of `comp`
            where = {lab: lab for lab in cat.labels}       # label of the blocks -> its label in the partial extension

            def times(a, g):
                full = list(self.vacuum)
                lam = list(self.vacuum)
                for t, b in enumerate(comp):
                    full[b], lam[b] = g[t], a[t]
                img = self.act(tuple(full), tuple(lam))
                return tuple(img[b] for b in comp)
            first = True                                   # cat is still the tensor product of the blocks

            def perm_of(g):
                """The permutation of the labels of cat by the current g: on the tensor product of the blocks the
                product of the actions on the blocks (Verlinde formula block by block), later the Verlinde formula of
                the partial extension."""
                if not first:
                    return current_action(cat, cat.index[where[g]])
                acts = [(lambda x: x) if g[t] == self.vacuum[b] else self._act[(b, g[t])].__getitem__
                        for t, b in enumerate(comp)]
                return [cat.index[tuple(f(x) for f, x in zip(acts, lab))] for lab in cat.labels]
            while len(reached) < len(proj):
                orders, score = {}, {}
                for g in proj:
                    if g not in reached:
                        x, order = g, 1
                        while x not in reached:
                            x, order = times(x, g), order + 1
                        orders[g] = order                  # the order of g modulo the subgroup reached
                        perm = perm_of(g)
                        fixed = 0                          # labels with a non-trivial stabilizer under <g>
                        for a in range(len(cat)):
                            b, t = perm[a], 1
                            while b != a:
                                b, t = perm[b], t + 1
                            fixed += t < order
                        score[g] = (-order, fixed, g)
                gen = min(score, key=score.get)            # the largest order first, then the fewest fixed points
                cat = extend_cyclic(cat, cat.index[where[gen]], perm_of(gen))
                first = False
                at = {}
                for lab in cat.labels:                     # (orbit of labels, character number)
                    if lab[1] == 0:
                        for x in lab[0]:
                            at[x] = lab
                where = {x: at[y] for x, y in where.items() if y in at}
                new, g = set(reached), gen
                for _ in range(orders[gen] - 1):
                    new |= {times(a, g) for a in reached}
                    g = times(g, gen)
                reached = new
            parts.append(cat)
        return tensor(parts) if len(parts) > 1 else parts[0]


def certify(partner, atlas_id, c_candidate, host_c):
    """The certificate that W = `partner` realizes the complex conjugate of the modular datum `atlas_id` at central
    charge host_c - c: returns {"certified": bool, "bijection": pi, ...}.  Certified means: c_W = host_c - c; a
    bijection pi of the modules of W with the simple objects of the datum such that h_W(i) + h(pi i) is an integer
    for every i and N^W_{ij}^k = N_{pi i, pi j}^{pi k} for all i, j, k (integers isolated by ball arithmetic)."""
    from flint import ctx
    d = data.datum(atlas_id)
    out = {"blocks": partner.blocks, "generators": [[list(x) for x in g] for g in partner.generators],
           "c_W": str(partner.c), "certified": False}
    if partner.c + F(c_candidate) != host_c:
        out["reason"] = "central charges do not add up to that of the host"
        return out
    old = ctx.prec
    ctx.prec = PREC
    try:
        cat = partner.category()
        P = len(cat)
        out["rank_W"] = P
        if P != d["rank"]:
            out["reason"] = "ranks differ"
            return out
        NW = check_modular(cat)
        SX = data.modular_S(d, PREC)
        hX = [F(x) for x in d["spins"]]
        hW = cat.h

        def close(z, w):
            return (z - w.conjugate()).contains(0) or abs(complex(z) - complex(w).conjugate()) < 1e-30
        cand = [[j for j in range(P) if (hW[i] + hX[j]).denominator == 1 and close(cat.S[i][i], SX[j][j])
                 and close(cat.S[0][i], SX[0][j])] for i in range(P)]
        perm, used = [None] * P, [False] * P

        def rec(i):
            if i == P:
                return True
            for j in cand[i]:
                if not used[j] and all(close(cat.S[i][m], SX[j][perm[m]]) for m in range(i)):
                    perm[i], used[j] = j, True
                    if rec(i + 1):
                        return True
                    perm[i], used[j] = None, False
            return False
        if 0 not in cand[0] or not rec(0):
            out["reason"] = "no bijection with h_W + h in Z and S_W = conj(S)"
            return out
        NX = data.fusion_tensor(d)
        ok = all(NW[i][j][k] == NX[perm[i]][perm[j]][perm[k]] for i in range(P) for j in range(P) for k in range(P))
        out["bijection"] = list(perm)
        out["certified"] = bool(ok and perm[0] == 0)
        out["statement"] = ("c_W = %s - c; h_W(i) + h(pi i) integral and N^W_ij^k = N_(pi i)(pi j)^(pi k) for all "
                            "i, j, k" % host_c)
        return out
    finally:
        ctx.prec = old
