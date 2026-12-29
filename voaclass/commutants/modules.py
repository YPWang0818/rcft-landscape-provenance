"""From the multiplicity spaces of an embedding to the modules of the commutant and their characters.

Let H be a holomorphic vertex operator algebra, A = L_{g_1}(k_1) (x) ... (x) L_{g_m}(k_m) an affine subalgebra with
H = sum_lambda L(lambda) (x) B_lambda, V = Com_H(A), and W = Ex_G(A) the extension of A by a group G of simple
currents.  `voaclass.gluing.analysis` states three conditions on the B_lambda:

  (N1) B_lambda = 0 unless lambda has trivial monodromy with G;
  (N2) B_lambda depends only on the G-orbit of lambda;
  (N3) B_lambda has a state of conformal weight 0 (for V) only for lambda in the orbit of 0, where it has one.

`analyse` computes the B_lambda to the depth needed for n coefficients of every module, and at least to the largest
conformal weight of a label, and has `voaclass.gluing.analysis.modules` check the conditions on everything computed
(a violation raises `Inconsistent`).  (N3) for all labels is the statement Com_H(V) = W (package docstring).  If V
is strongly rational, the irreducible modules of V are then the B_lambda, one per orbit of trivial monodromy; an
orbit whose stabilizer in G has order s > 1 (a "fixed point") gives a B_lambda that is the sum of s irreducible
modules.

Fixed points.  The s modules of a fixed point are known here only through their sum.  They are given the character
B_lambda / s when h - c/24 > 0 for every fixed point of the specification, by the following argument, which is not a
computation.  The dual group of G acts on W by automorphisms and so on Rep(W) by braided autoequivalences, permuting
the s copies of each fixed point transitively; Rep(V) is the braid-reversed category, so these permutations commute
with the modular representation of V.  The differences chi_copy - B_lambda / s then form a vector-valued modular
function of weight 0 for a unitary representation of SL(2, Z), holomorphic in the upper half plane, with leading
exponents h - c/24; when all of these are positive it vanishes at the cusp, its norm is an invariant subharmonic
function tending to 0 at the cusp, and it is 0.  When some fixed point has h - c/24 <= 0 the split is not determined
by this argument.  A second argument covers some of those cases: when charge conjugation in Rep(W) permutes the copies
of a fixed point transitively (`conjugate_copies`), the corresponding modules of V are dual to each other, and dual
modules have the same character.  A fixed point with h - c/24 <= 0 that is not of this kind raises `Undetermined`.
"""
import itertools
from fractions import Fraction as F
from math import ceil

from .. import affine
from ..gluing import analysis, partner
from ..gluing import branching as br


class Inconsistent(ValueError):
    """The multiplicity spaces violate a necessary condition for Com(Com(W)) = W."""


class Undetermined(NotImplementedError):
    """The characters of the modules of a fixed point are not determined by their sum."""


class CurrentGroup:
    """W = Ex_G(blocks): the affine blocks, the group G of simple currents and its action on the labels.  The
    interface is that of `voaclass.gluing.partner.Partner` as far as `voaclass.gluing.analysis.modules` uses it
    (group, labels, h, act, is_local, orbits, c); no S matrix is computed.

    The simple currents of L_g(k) used here are the modules k omega_i with omega_i a cominimal weight (mark 1);
    fusion with k omega_i is the automorphism of the fundamental alcove

        lambda -> k omega_i + w_i(lambda),      w_i the element of the Weyl group with w_i(rho) = rho - h omega_i

    (Fuchs, Commun. Math. Phys. 136 (1991) 345; the alcove of level h has the single interior weight rho, which the
    automorphism fixes).  w_i is found by reflecting rho - h omega_i into the dominant chamber.  The tests compare
    the action with the one that `voaclass.gluing.partner` derives from the Verlinde formula."""

    def __init__(self, blocks, generators):
        self.blocks = list(blocks)
        self.targets = [partner.parse_block(b) for b in self.blocks]
        self._rd = [affine.root_data(s, n) for s, n, _ in self.targets]
        self._labels = [[tuple(l) for l in affine.level_weights(rd, k)]
                        for rd, (_, _, k) in zip(self._rd, self.targets)]
        self._h = [{l: affine.conformal_weight(rd, l, k) for l in labs}
                   for rd, labs, (_, _, k) in zip(self._rd, self._labels, self.targets)]
        self.c = sum((affine.central_charge(rd, k) for rd, (_, _, k) in zip(self._rd, self.targets)), F(0))
        self.vacuum = tuple((0,) * rd.rank for rd in self._rd)
        self.generators = [tuple(tuple(int(x) for x in l) for l in g) for g in generators]
        self._words = {}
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
        if any(self.h(g).denominator != 1 for g in self.group):
            raise ValueError("a current of non-integral conformal weight")

    def _word(self, b, lab):
        """The simple reflections (in the order of application) whose product is w_i for the current `lab` of
        block b."""
        if (b, lab) not in self._words:
            rd, k = self._rd[b], self.targets[b][2]
            marks = max(rd.pos_roots, key=sum)
            node = [i for i in range(rd.rank) if lab[i]]
            if len(node) != 1 or lab[node[0]] != k or marks[node[0]] != 1:
                raise ValueError(f"{lab} is not a simple current k omega_i of {self.blocks[b]}")
            A = br.cartan_matrix(rd)
            x = [1] * rd.rank
            x[node[0]] -= rd.h_dual
            word = []
            while True:
                neg = [j for j in range(rd.rank) if x[j] < 0]
                if not neg:
                    break
                j = neg[0]
                x = [x[t] - x[j] * A[j][t] for t in range(rd.rank)]
                word.append(j)
            assert x == [1] * rd.rank
            # s_{j_m} ... s_{j_1} (rho - h omega_i) = rho, so w_i = s_{j_1} ... s_{j_m}: apply j_m first
            self._words[(b, lab)] = (word[::-1], A)
        return self._words[(b, lab)]

    def h(self, lam):
        """The conformal weight of the module L(lam_1) (x) ... (x) L(lam_m) of the affine algebra."""
        return sum((hb[l] for hb, l in zip(self._h, lam)), F(0))

    def act(self, g, lam):
        """The fusion product of the simple current g with the label lam (both tuples of block labels)."""
        out = []
        for b, (j, l) in enumerate(zip(g, lam)):
            if j == self.vacuum[b]:
                out.append(l)
                continue
            word, A = self._word(b, j)
            x = list(l)
            for i in word:
                x = [x[t] - x[i] * A[i][t] for t in range(len(x))]
            out.append(tuple(a + c for a, c in zip(x, j)))
        return tuple(out)

    def labels(self):
        """Every label of the affine algebra: the tuples of integrable weights of the blocks."""
        return [tuple(t) for t in itertools.product(*self._labels)]

    def is_local(self, lam):
        """Trivial monodromy with every current: h(J) + h(lam) - h(J lam) is an integer."""
        return all((self.h(g) + self.h(lam) - self.h(self.act(g, lam))).denominator == 1 for g in self.group)

    def orbits(self):
        """[(orbit as a sorted list of labels, order of the stabilizer)] over the labels with trivial monodromy."""
        out, seen = [], set()
        for lam in self.labels():
            if lam in seen or not self.is_local(lam):
                continue
            orb = sorted({self.act(g, lam) for g in self.group})
            seen.update(orb)
            out.append((orb, len(self.group) // len(orb)))
        return out


def current_group(blocks, generators):
    """The partner W = Ex_G(blocks) as a `CurrentGroup`: blocks = ['A1,13', 'E7,1', ...], generators = one label
    (a list of Dynkin labels) per block for every generator of G."""
    return CurrentGroup(blocks, generators)


def analyse(blocks, generators, spaces, c_host, n):
    """The modules of V = Com_H(Ex_G(blocks)) with the record of how they were obtained:

        {"c": central charge of V, "modules": [(h, [a_0, ..., a_{n-1}])], "depth": N, "group_order": |G|,
         "fixed_points": [{"h", "stabilizer", "rule"}]}

    spaces(N) must return the multiplicity spaces {flat labels: [B[0..N]]} of the host through L_0 = N.  N is first
    chosen just large enough to see the lowest state of every module and then raised to the depth that n
    coefficients of every module need.  "rule" says why the modules of a fixed point have equal characters
    ("positive exponents" or "dual modules", module docstring)."""
    prt = current_group(blocks, generators)
    c = F(c_host) - prt.c
    top = max(min(prt.h(l) for l in orb) for orb, _ in prt.orbits())
    floor_N = int(ceil(max(prt.h(l) for l in prt.labels())))       # (N3) is tested for every label
    N = int(ceil(top)) + 2
    deepened = 0
    while True:
        B = spaces(N)
        try:
            mods = analysis.modules(prt, B, N)
        except analysis.Refused as exc:
            raise Inconsistent(str(exc)) from None
        low = [analysis.lowest_weight(m) for m in mods]
        if any(x is None for x in low):
            if deepened == 3:
                raise Inconsistent("a module of the partner has an empty multiplicity space through L_0 = %d: "
                                   "W is not the double commutant" % N)
            deepened += 1
            N += 4
            continue
        need = max(floor_N, max(int(ceil(m["h_lambda"] + x)) + n - 1 for m, x in zip(mods, low)))
        if need <= N:
            break
        N = need
    rows, fixed = [], []
    for m, h in zip(mods, low):
        coef = [m["values"][h + i] for i in range(n)]
        if m["stabilizer"] == 1:
            rows.append((h, coef))
        else:
            fixed.append((h, coef, m["stabilizer"], frozenset(tuple(l) for l in m["orbit"])))
    record = []
    if fixed:
        dual = conjugate_copies(prt) if any(h - c / 24 <= 0 for h, _, _, _ in fixed) else set()
        bad = [h for h, _, _, orb in fixed if h - c / 24 <= 0 and orb not in dual]
        if bad:
            raise Undetermined("fixed points of the current group with h - c/24 <= 0 (h = %s) whose modules are not "
                               "dual to each other: their characters are not determined by the multiplicity space"
                               % ", ".join(str(h) for h in bad))
        for h, coef, s, orb in fixed:
            if any(x % s for x in coef):
                raise Inconsistent("the multiplicity space of a fixed point is not divisible by the order of its "
                                   "stabilizer")
            rows.extend([(h, [x // s for x in coef])] * s)
            record.append({"h": h, "stabilizer": s,
                           "rule": "positive exponents" if h - c / 24 > 0 else "dual modules"})
    rows.sort(key=lambda r: (r[0], r[1]))
    return {"c": c, "modules": rows, "depth": N, "group_order": len(prt.group), "fixed_points": record}


def modules(blocks, generators, spaces, c_host, n):
    """[(h, [a_0, ..., a_{n-1}])] for every irreducible module of V = Com_H(Ex_G(blocks)) (`analyse`)."""
    return analyse(blocks, generators, spaces, c_host, n)["modules"]


def conjugate_copies(prt):
    """The fixed points of W = `prt` whose copies are permuted transitively by charge conjugation, as a set of
    orbits (frozensets of flat labels).  The modular S matrix of W is that of `voaclass.gluing.partner` (the formula
    of Fuchs, Schellekens and Schweigert for the fixed points, tested there for S^2 = C, (ST)^3 = S^2 and the
    Verlinde formula) and the conjugation is C = S^2.  An empty set when that module does not cover the extension."""
    try:
        full = partner.Partner(prt.blocks, [[tuple(l) for l in g] for g in prt.generators])
        cat = full.category()
        N = partner.check_modular(cat)
    except (NotImplementedError, ArithmeticError):
        return set()
    comps = full.components()

    def flat(label):
        """a flat label of the affine algebra in the orbit that the label of the category stands for"""
        parts = label if len(comps) > 1 else (label,)
        lam = [None] * len(prt.blocks)
        for (comp, proj), part in zip(comps, parts):
            rep = part[0][0] if len(proj) > 1 else part
            for b, l in zip(comp, rep):
                lam[b] = l
        return tuple(lam)
    orbit_of = {}
    for orb, _ in prt.orbits():
        fs = frozenset(tuple(x for part in l for x in part) for l in orb)
        for l in orb:
            orbit_of[l] = fs
    copies = {}
    for i, label in enumerate(cat.labels):
        copies.setdefault(orbit_of[flat(label)], []).append(i)
    # the dual of i is the label j with N_ij^0 = 1
    dual = [next(j for j in range(len(cat)) if N[i][j][0]) for i in range(len(cat))]
    out = set()
    for orb, idx in copies.items():
        if len(idx) < 2:
            continue
        seen, cur = {idx[0]}, dual[idx[0]]
        while cur not in seen:
            seen.add(cur)
            cur = dual[cur]
        if seen == set(idx):
            out.add(orb)
    return out
