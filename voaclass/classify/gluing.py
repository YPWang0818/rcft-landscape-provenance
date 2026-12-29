"""Group G of the classification with hosts of central charge 8 and 16: the gluing principle with a partner on the
conjugate datum (paper, Section "Classification": "The gluing principle", "Alternative current algebras", "The two
candidates with two VOAs").

The partner.  data/partners.json gives per candidate a VOA W = Ex_G(L_g1(k1) x ... x L_gm(km)) on the complex conjugate
of its modular datum, the central charge c(H) of the holomorphic host, the argument, and why a matching Cartan datum is
one conjugacy class of embeddings.  W is certified (voaclass.gluing.partner.certify: c_W = c(H) - c, a bijection of the
modules of W with the simple objects of the datum, h_W + h integral, equal fusion rules).

The argument "gluing" (the datum determines the category: voaclass.gluing.category).  Every VOA V on the candidate is Com_H(iota W) for an embedding iota of the
affine algebra of W into H = V_E8 (c(H) = 8), V_E8+E8 or V_D16+ (c(H) = 16) with Com(Com) = W.  (Conversely the commutant
of such an embedding is a VOA on the datum if it is strongly rational; the count needs only the first direction.)  The embeddings are listed as Cartan data, a superset of the embeddings up to Aut(H)
(`embeddings`), cut by two exact necessary conditions: the adjoint representation of e8 restricted along a datum is a
character of the embedded algebra (`is_representation`), and in so(32) the centralizer of the representation, which is
V_1 of the commutant, has dimension n_1 (`centralizer_dim`).  Each remaining embedding is analysed by
voaclass.gluing.analyse_embedding (exact multiplicity spaces of H, the conditions for Com(Com) = W, the modules of the
commutant against the rows), at the depths 1, 2, ..., N (`analyse`).

Counting.  A matching Cartan datum is one conjugacy class: in so(32) by Malcev (the representation and the spinor
coset), in e8 by Dynkin and Malcev for sl2, for regular subalgebras, and in general by Minchenko's Theorem 7, except for
the shapes of his Table 9 (`table9`).  Such a datum needs the entry "classes" of data/partners.json: its classes with the
weight-one Lie algebra V_1 of each commutant (sl3 of index 6: two classes, centralizers sl2 of index 1 and 16, Minchenko's
Table 14); a class is excluded when V_1 is conformal (c = c_Sugawara(V_1)) and a row of the candidate is not a
non-negative integral combination of characters of L(V_1) (`decomposes`).  When several classes remain, the fixed points
are tested (voaclass.gluing.fixedpoint.decide).  The number of classes is an upper bound for the number of VOAs, exact
when it is 1 (the candidate is identified) or when as many realizations with pairwise different V_1 (levels included,
Lemma "claut") are built (voaclass.identify.verify_two; Nos. 364 and 550).

The argument "alternative".  The admissible current algebras that the theorems of
voaclass.classify.current decide give the count; another one g' is excluded when no joint Cartan datum of g' + W_1 in H_1
(levels as Dynkin indices) restricts to a Cartan datum of W that reproduces the candidate.

    classify(index, identified=True) -> {"status", "n_voas", "why", "argument", "partner", "matches", ...}
    partner(index), candidates()     -> the entries of data/partners.json
    analyse(index, entry)            -> the certificate and the outcome of the embeddings
    generator_constant_terms(index)  -> Step 3 for every Cartan datum: the constant term of b_J for the generators J of G
                                        (No. 364: none for nine data, 1 for the tenth)
"""
import collections
import itertools
import time
from fractions import Fraction as F

from .. import data, gluing
from ..gluing import commutant, e8, fixedpoint, partner as _partner, so32

ARGUMENTS = ("gluing", "alternative")
TABLE9_PARTNERS = ({"A2"}, {"B2"}, {"G2"}, {"D4"})        # h0 in sl3 + h0 (besides 3 sl2 and 4 sl2)


def _load():
    return {e["index"]: e for e in data._load("partners.json")["partners"]}


def partner(index):
    """The entry of data/partners.json for candidate `index` (None when there is none)."""
    return _load().get(index)


def candidates():
    """The candidate numbers with a partner in data/partners.json."""
    return sorted(_load())


# ---------------------------------------------------------------------------
# embeddings and their analysis
# ---------------------------------------------------------------------------

def centralizer_dim(rep):
    """The dimension of the centralizer in so(32) of the image of an orthogonal representation (a list from
    `voaclass.gluing.so32.orthogonal_representations`)."""
    dim = 0
    for item in rep:
        if item[0] == "trivial":
            m = item[1]
            dim += m * (m - 1) // 2
            continue
        p, m, dfac = item
        if dfac == 2:
            dim += m * m                                   # rho + rho^*, multiplicity m: gl(m)
        elif p.fs > 0:
            dim += m * (m - 1) // 2                        # real: so(m)
        else:
            dim += (m // 2) * (m + 1)                      # quaternionic, m even: sp(m / 2)
    return dim


def d16_embeddings(targets, n_1):
    """(embeddings into so(32) whose centralizer has dimension n_1, the number of representations skipped)."""
    import numpy as np
    out, skipped = [], 0
    for rep in so32.orthogonal_representations(list(targets)):
        if centralizer_dim(rep) != n_1:
            skipped += 1
            continue
        H2 = so32.coroot_coordinates(rep, list(targets))
        zero = any(not H2[:, i].any() for i in range(16))
        for chi in ((+1,) if zero else (+1, -1)):
            out.append({"host": "D16+", "representation": so32.describe(rep), "H2": np.asarray(H2), "chirality": chi,
                        "_rep": rep})
    return out, skipped


WEYL_LIMIT = 50000          # the character test of a copy of e8 is made for Weyl groups up to this order


def weyl_order(series, n):
    """The order of the Weyl group of the simple Lie algebra (series, n)."""
    import math
    fixed = {"G2": 12, "F4": 1152, "E6": 51840, "E7": 2903040, "E8": 696729600}
    if series in fixed:
        return fixed[series]
    if series == "A":
        return math.factorial(n + 1)
    if series in ("B", "C"):
        return 2 ** n * math.factorial(n)
    return 2 ** (n - 1) * math.factorial(n)


def is_representation(emb, targets):
    """Is the adjoint representation of e8, restricted along the Cartan datum, a character of the embedded algebra in
    every copy (a necessary condition for a subalgebra; `voaclass.gluing.e8.is_character`)?  `e8.joint_cartan_data`
    tests only the factors with Weyl groups of at most 1152 elements; here every copy is tested jointly when the order of
    its Weyl group is at most WEYL_LIMIT, else factor by factor where possible."""
    import numpy as np
    from ..affine import root_data
    from ..gluing.branching import cartan_matrix
    if emb["host"] == "D16+":
        return True
    copies = [dict(enumerate(emb["coroots"]))] if emb["host"] == "E8" else \
        [{f: cr for f, (_, cr) in emb[s].items()} for s in "ab"]
    for copy in copies:
        fs = sorted(copy)
        groups = [fs] if fs and np.prod([float(weyl_order(*targets[f][:2])) for f in fs]) <= WEYL_LIMIT else \
            [[f] for f in fs if weyl_order(*targets[f][:2]) <= WEYL_LIMIT]
        for grp in groups:
            if not grp or all(weyl_order(*targets[f][:2]) <= 1152 for f in grp) and len(grp) == len(fs):
                continue                                   # already tested by e8.joint_cartan_data
            mats = [cartan_matrix(root_data(*targets[f][:2])) for f in grp]
            r = sum(len(m) for m in mats)
            A, o = [[0] * r for _ in range(r)], 0
            for m in mats:
                for i in range(len(m)):
                    for j in range(len(m)):
                        A[o + i][o + j] = m[i][j]
                o += len(m)
            H = np.concatenate([np.asarray(copy[f], dtype=np.int64).reshape(-1, 8) for f in grp])
            W = np.concatenate([(e8.roots() @ H.T) // 4, np.zeros((8, r), dtype=np.int64)])
            if not e8.is_character(A, W):
                return False
    return True


def embeddings(targets, host, n_1, hosts=None):
    """The embeddings of the affine algebra with simple factors `targets` into the hosts of central charge `host`:
    ([embedding], {"D16+": number of so(32) representations whose centralizer does not have dimension n_1,
    "not a representation": number of Cartan data of e8 failing `is_representation`})."""
    skipped = {}
    if host == 8:
        out = list(gluing.e8_embeddings(targets))
    else:
        hosts = hosts or ("E8+E8", "D16+")
        out = list(gluing.e16_embeddings(targets)) if "E8+E8" in hosts else []
    keep = [e for e in out if is_representation(e, targets)]
    if len(keep) < len(out):
        skipped["not a representation"] = len(out) - len(keep)
    out = keep
    if host != 8 and "D16+" in hosts:
        d16, skipped["D16+"] = d16_embeddings(targets, n_1)
        out += d16
    return out, skipped


def pieces(emb, targets):
    """The simple factors in each copy of e8: [[(series, n, Dynkin index)]] (one list per copy), or None for so(32)."""
    if emb["host"] == "E8":
        return [[tuple(targets[f][:2]) + (targets[f][2],) for f in range(len(targets))]]
    if emb["host"] == "E8+E8":
        return [[tuple(targets[f][:2]) + (int(emb[s][f][0]),) for f in sorted(emb[s])] for s in "ab"]
    return None


def _type(p):
    series, n, _ = p
    return series if n is None else f"{series}{n}"


def table9(copy):
    """The shape of Minchenko's Table 9 (embeddings into E8 whose linear equivalence class can hold several conjugacy
    classes) that the factors of one copy of e8 may have, or None.  Conservative: the shapes are recognized by the types
    of the factors (and the index for sl3 alone), not by the regular subalgebra containing them; a subalgebra all of
    whose factors are simply laced of index 1 is regular, determined by its root subsystem up to W(E8), and never
    flagged."""
    types = sorted(_type(p) for p in copy)
    if all(p[2] == 1 and p[0] in ("A", "D", "E6", "E7", "E8") for p in copy):
        return None
    if types == ["A2"]:
        return "sl3 of index %d" % copy[0][2] if copy[0][2] in (6, 10) else None
    if "A2" in types:
        rest = list(types)
        rest.remove("A2")
        if set(rest) in TABLE9_PARTNERS and len(rest) == 1 or rest in (["A1"] * 3, ["A1"] * 4):
            return "sl3 + " + " + ".join(rest)
    if types == ["A3", "B2"]:
        if all(q[2] == 1 for q in copy) and len(so5_sl4_classes()) == 2:
            return None                     # indices (1, 1): the Cartan datum fixes the class (so5_sl4_classes)
        return "so5 + sl4"
    return None


def so5_sl4_classes():
    """sl4 + so5, both of index 1, in e8: every such subalgebra is conjugate to one of two, told apart by the decomposition of
    248.  An sl4 of index 1 is regular (simply laced, index 1), so a regular A3, unique up to W(E8), with centralizer D5 =
    so(10) (A3 + D5 of maximal rank in E8); the so5 lies in that so(10) with index 1 (so(10) has index 1), i.e. its
    representation on the vector 10 is orthogonal of index 2 (the index of the vector of so(10)): 5 + 5x1 or (4 x 2) + 2x1
    (the 4 of so5 = sp4 has index 1, the 5 index 2), one class each under O(10), hence under SO(10) (a trivial summand).  Under
    A3 + D5, 248 = (15,1) + (1,45) + (6,10) + (4,16) + (4b,16b), with 45 = Lambda^2 10 and 16 the spinor: for 5 + 5x1 the 16 is
    4 x (4) (so5 + so5 in so10), for (4 x 2) + 2x1 it is 4 + 4 + 5 + 3x1 (so8 + so2 in so10 and triality in so8 > sp4 + sp2).
    Returns {name: the multiset of (sl4 module, so5 module) of 248}; two different multisets: the Cartan datum (the restriction
    of the weights of 248) determines the class, so a datum of this shape is one conjugacy class."""
    import collections as _c

    def lam2(parts):                                    # Lambda^2 of a sum of so5 modules (names: "1", "4", "5")
        sq = {"1": [], "4": ["5", "1"], "5": ["10"]}    # Lambda^2 4 = 5 + 1, Lambda^2 5 = 10 (adjoint)
        prod = {("1", "1"): ["1"], ("1", "4"): ["4"], ("1", "5"): ["5"], ("4", "4"): ["10", "5", "1"],
                ("4", "5"): ["16"], ("5", "5"): ["14", "10", "1"]}
        out = []
        for i, a in enumerate(parts):
            out += sq[a]
            for b in parts[i + 1:]:
                out += prod[tuple(sorted((a, b)))]
        return out
    cases = {"5 + 5x1": (["5"] + ["1"] * 5, ["4"] * 4), "(4 x 2) + 2x1": (["4", "4", "1", "1"], ["4", "4", "5", "1", "1", "1"])}
    out = {}
    for name, (ten, sixteen) in cases.items():
        m = _c.Counter({("15", "1"): 1})
        for x in lam2(ten):
            m[("1", x)] += 1
        for x in ten:
            m[("6", x)] += 1
        for x in sixteen:
            m[("4", x)] += 1
            m[("4b", x)] += 1
        dims = {"1": 1, "4": 4, "5": 5, "10": 10, "14": 14, "16": 16, "15": 15, "6": 6, "4b": 4}
        if sum(k * dims[a] * dims[b] for (a, b), k in m.items()) != 248:
            raise ArithmeticError(f"so5 + sl4 ({name}): the decomposition of 248 has the wrong dimension")
        out[name] = dict(m)
    if len({tuple(sorted(v.items())) for v in out.values()}) != len(out):
        return {}
    return out


def _cost(emb, targets):
    """A rough order of the cost of the multiplicity spaces: the host, then the factors divided out by a Weyl-Kac
    denominator with a large Weyl group."""
    big = sum(e8.weyl_group_order(s, n) for s, n, k in targets if not commutant.uses_coset_decomposition(s, n, k))
    return ({"E8": 0, "E8+E8": 1, "D16+": 2}[emb["host"]], big)


class _Engine:
    """The multiplicity spaces of `voaclass.gluing._Engine`, kept for the last partner's affine algebra: candidates with
    the same partner (several tables of one datum) share the spaces of every embedding."""
    _last = None

    def __init__(self, targets):
        self.targets = list(targets)
        self._inner = gluing._Engine(targets)
        self._memo = {}

    @classmethod
    def get(cls, targets):
        if cls._last is None or cls._last.targets != list(targets):
            cls._last = cls(targets)
        return cls._last

    def spaces(self, emb, N, flavour=None):
        if flavour is not None:
            return self._inner.spaces(emb, N, flavour)
        key = (_emb_key(emb), N)
        if key not in self._memo:
            self._memo[key] = self._inner.spaces(emb, N)
        return self._memo[key]


def _emb_key(emb):
    if emb["host"] == "D16+":
        return ("D16+", emb["H2"].tobytes(), emb["chirality"])
    return repr(sorted(gluing._describe(emb).items()))


def analyse(index, entry, identified=True):
    """Certify the partner, list the embeddings and analyse them: {"certificate", "n_embeddings", "outcomes",
    "matches", "unanalysed", "skipped", ...}.

    Each embedding is analysed at the depths 1, 2, ..., N (N = `voaclass.gluing.depths`): a refusal or a mismatch is final
    at the depth where it appears (almost all appear at depth 1), a match is confirmed at the next depth.  The embeddings
    with a shape of Minchenko's Table 9 are analysed first, then the others in the order of `_cost`.  For an
    identified candidate the analysis stops as soon as at most one class of embeddings can be left (the matches so far
    plus the embeddings not analysed, a resolved Table 9 datum counting its classes not excluded): the candidate's VOA is
    the commutant of one of them, so there is exactly one.  The embeddings not analysed are listed under "unanalysed"."""
    cand = data.candidate(index)
    rows = gluing.candidate_rows(cand)
    prt = _partner.Partner(entry["blocks"], entry["generators"])
    cert = _partner.certify(prt, cand["atlas_id"], cand["c"], entry["host"])
    out = {"certificate": {k: cert[k] for k in ("certified", "c_W", "bijection", "reason") if k in cert}}
    if not cert["certified"]:
        return out
    targets = list(prt.targets)
    N1, _ = gluing.depths(prt, rows)
    engine = _Engine.get(targets)
    embs, skipped = embeddings(targets, entry["host"], cand["n_1"])
    items = []
    for emb in embs:
        pcs = pieces(emb, targets)
        t9 = [t for t in (table9(c) for c in pcs) if t] if pcs else []
        items.append({"emb": emb, "pieces": pcs, "table9": t9, "weight": _weight(index, entry, t9)})
    items.sort(key=lambda it: (not it["table9"], _cost(it["emb"], targets)))
    counts = collections.Counter({{"D16+": "mismatch (dimension of V_1)", "not a representation": "refused (not a "
                                   "representation)"}[k]: v for k, v in skipped.items() if v})
    matches, left = [], list(items)
    while left and not (identified and sum(it["weight"] for it in matches + left) <= 1 and not left[0]["table9"]):
        it = left.pop(0)
        emb = it["emb"]
        res = gluing.analyse_embedding(engine, prt, emb, rows, list(range(1, N1 + 1)))
        mods = res.pop("_mods", None)
        counts[res["outcome"]] += 1
        if res["outcome"] != "match":
            continue
        it.update(n_1=res.get("n_1"), modules=res.get("modules"),
                  fixed_points=any(x["stabilizer"] > 1 for x in mods), mods=mods)
        matches.append(it)
    if left:
        counts["not analysed"] = len(left)
    out.update(n_embeddings=len(items) + sum(skipped.values()), outcomes=dict(counts), matches=matches,
               unanalysed=left, skipped=skipped, depth=N1, _engine=engine, _partner=prt, _rows=rows)
    return out


def generator_constant_terms(index):
    """Step 3 of the gluing principle for every Cartan datum of the enumeration (`embeddings`, all of them, none skipped): the
    double commutant of the embedding is the partner W = Ex_G(A) only if every simple current J generating G occurs in the host
    at its lowest weight h_J, i.e. the multiplicity series b_J of L(J) has a constant term (a vector of weight 0 for the
    commutant).  Computed: b_J through the host weight h_J (exact multiplicity spaces, voaclass.gluing engine) and its
    coefficient at h_J.  Returns {"generators": [[labels, h_J]], "data": [{"emb", "constant_terms", "outcome"}]} with the
    outcome of the full analysis of each datum (refused / mismatch / match).  For No. 364: of the ten Cartan data, b_J has no
    constant term for nine (L(J), of lowest weight 3, does not occur in weight 3), and the constant term 1 for the tenth, the
    one that matches."""
    entry = partner(index)
    cand = data.candidate(index)
    rows = gluing.candidate_rows(cand)
    prt = _partner.Partner(entry["blocks"], entry["generators"])
    targets = list(prt.targets)
    engine = _Engine.get(targets)
    embs, _ = embeddings(targets, entry["host"], cand["n_1"])
    gens = [tuple(x for lab in g for x in lab) for g in prt.generators]
    hJ = [prt.h(tuple(tuple(lab) for lab in g)) for g in prt.generators]
    if any(F(h).denominator != 1 for h in hJ):
        raise ArithmeticError("a generator of G has non-integral weight")
    N1, _ = gluing.depths(prt, rows)
    out = []
    top = int(max(hJ))
    for emb in embs:
        B = engine.spaces(emb, top)
        const = [int(B[J][int(h)]) if J in B and len(B[J]) > int(h) else 0 for J, h in zip(gens, hJ)]
        res = gluing.analyse_embedding(engine, prt, emb, rows, list(range(1, N1 + 1)))
        out.append({"emb": _describe({"emb": emb, "pieces": pieces(emb, targets), "table9": []}), "constant_terms": const,
                    "outcome": res["outcome"]})
    return {"generators": [[list(g), str(h)] for g, h in zip(gens, hJ)], "data": out}


def outer_symmetries(copy, targets):
    """The group O_i of the paper (Section "The gluing principle", before Lemma "diagonal"), modulo inner automorphisms: the
    permutations of isomorphic factors with diagram automorphisms that preserve the Cartan datum of one copy of e8 up to W(E8).
    copy = {factor: (index, images of the simple coroots)}; returns [(permutation as a tuple of factors, diagram automorphisms)]
    without the identity."""
    from ..affine import root_data
    from .current import diagram_symmetries
    fs = sorted(copy)
    kinds = [tuple(targets[f][:2]) for f in fs]
    key = lambda vs: tuple(tuple(int(x) for x in v) for v in e8.canonical(vs))                                 # noqa: E731
    base = key([v for f in fs for v in copy[f][1]])
    name = lambda t: root_data(f"{t[0]}{t[1]}", None) if t[0] in "EFG" else root_data(*t)                      # noqa: E731
    diag = [diagram_symmetries(name(t)) for t in kinds]
    out = []
    for perm in itertools.permutations(range(len(fs))):
        if any(kinds[q] != kinds[i] or copy[fs[q]][0] != copy[fs[i]][0] for i, q in enumerate(perm)):
            continue
        for ds in itertools.product(*diag):
            trivial = all(q == i and list(d) == sorted(d) for i, (q, d) in enumerate(zip(perm, ds)))
            if not trivial and key([copy[fs[q]][1][k] for q, d in zip(perm, ds) for k in d]) == base:
                out.append((tuple(fs[q] for q in perm), ds))
    return out


def exceptional(index):
    """The matching embeddings of candidate `index` in e8 + e8 for which an automorphism that is not inner on a factor common to both
    copies preserves the Cartan datum of one copy: [{"indices", "a", "b"}], the cases that Lemma "diagonal" of the paper treats."""
    entry = partner(index)
    if entry is None or entry["host"] != 16 or entry["argument"] != "gluing":
        return []
    res = analyse(index, entry)
    targets, out = list(res["_partner"].targets), []
    for it in res["matches"] + res["unanalysed"]:
        emb = it["emb"]
        if emb["host"] != "E8+E8":
            continue
        common, found = set(emb["a"]) & set(emb["b"]), {}
        for side in "ab":
            fs = sorted(emb[side])
            found[side] = [(q, d) for q, d in outer_symmetries(emb[side], targets)
                           if common & {f for f, g, e in zip(fs, q, d) if f != g or list(e) != sorted(e)}]
        if found["a"] or found["b"]:
            out.append({"indices": [{f: int(emb[side][f][0]) for f in emb[side]} for side in "ab"], **found})
    return out


def _describe(it):
    emb = it["emb"]
    d = {"host": emb["host"], "pieces": it["pieces"], "table9": it["table9"]}
    for k in ("n_1", "modules", "fixed_points", "fixed_point_test"):
        if k in it:
            d[k] = it[k]
    if emb["host"] == "D16+":
        d.update(representation=emb["representation"], chirality=emb["chirality"])
    else:
        d["cartan_datum"] = {k: v for k, v in gluing._describe(emb).items() if k != "host"}
    return d


def _weight(index, entry, t9):
    """The number of classes of embeddings that a Cartan datum can stand for: 1, or for a shape of Minchenko's Table 9
    the classes of the entry "classes" of data/partners.json that the conformal test does not exclude (2 when the entry
    gives no resolution: the datum is then reported unresolved)."""
    if not t9:
        return 1
    rec = entry.get("classes")
    if not rec:
        return 2
    return sum(1 for c in rec["classes"] if not _excluded(index, c))


_EXCLUDED = {}


def _excluded(index, c):
    """Is the class c (an item of the entry "classes") excluded by the conformal test?  Raises when it is recorded as
    excluded and the test does not exclude it."""
    key = (index, tuple(c.get("weight_one") or ()))
    if key not in _EXCLUDED:
        if not c.get("excluded"):
            _EXCLUDED[key] = False
        else:
            keys = c["weight_one"]
            if _sugawara(keys) != F(data.candidate(index)["c"]):
                raise ArithmeticError(f"V_1 = {' + '.join(keys)} is not conformal: the conformal test does not apply")
            ok, r = decomposes(index, keys)
            if ok:
                raise ArithmeticError(f"the rows decompose into characters of L(V_1), V_1 = {' + '.join(keys)}")
            _EXCLUDED[key] = r
    return _EXCLUDED[key] is not False


# ---------------------------------------------------------------------------
# the conformal test of a class with known V_1
# ---------------------------------------------------------------------------

def decomposes(index, keys):
    """Is every row of the candidate a non-negative integral combination of characters of L(V_1), V_1 the reductive
    algebra `keys` (affine blocks such as "A1,16"; an exhaustive search on the 16 stored coefficients)?  Returns
    (bool, the first row that does not decompose)."""
    from ..standard.blocks import block
    from .current import _product_series, decompositions
    import itertools
    cand = data.candidate(index)
    blocks = [block(k) for k in keys]
    n = min(len(c) for c in cand["characters"])
    labs = [(L, sum((b.h(x) for b, x in zip(blocks, L)), F(0))) for L in itertools.product(*[b.labels() for b in blocks])]
    for r, (h, row) in enumerate(zip(cand["h"], cand["characters"])):
        h = F(h)
        cols = [(F(0), [0] * n, ["zero"])]
        for L, hL in labs:
            off = hL - h
            if off.denominator != 1 or off < 0 or off >= n:
                continue
            ser = _product_series(blocks, L, n, n - int(off))
            cols.append((off, [0] * int(off) + ser, [L]))
        cols.sort(key=lambda t: t[0])
        cols = [cols[0]] + sorted(cols[1:], key=lambda t: t[0])
        if not decompositions(list(row[:n]), cols, limit=1):
            return False, r
    return True, None


def _sugawara(keys):
    from ..moments.branching import sugawara
    return sugawara(list(keys))


# ---------------------------------------------------------------------------
# the arguments
# ---------------------------------------------------------------------------

def _classes(index, entry, res):
    """The classes of embeddings that can give a VOA on the candidate, [{"item", "weight_one"}], and the notes on the
    classes excluded or merged."""
    classes, notes = [], []
    for it in res["matches"] + res["unanalysed"]:
        if not it["table9"]:
            classes.append({"item": it, "weight_one": None})
            continue
        for c in entry["classes"]["classes"]:
            keys = c.get("weight_one")
            if keys is None:                              # a class recorded without its weight-one algebra
                classes.append({"item": it, "weight_one": None})
                continue
            if "n_1" in it and sum(_dim(x) for x in keys) != it["n_1"]:
                raise ArithmeticError(f"the recorded V_1 = {' + '.join(keys)} does not have dimension n_1 = {it['n_1']}")
            if _excluded(index, c):
                row = _EXCLUDED[(index, tuple(keys))]
                notes.append(f"the class with V_1 = {' + '.join(keys)}: c = c_Sugawara(V_1), and row {row} "
                             "of the candidate is not a non-negative integral combination of characters of L(V_1)")
                continue
            classes.append({"item": it, "weight_one": list(keys)})
    if len(classes) > 1:                                  # fixed points: the weights of V_1 against the rows
        kept = []
        for c in classes:
            it = c["item"]
            if it.get("fixed_points") and c["weight_one"] is None:
                d = fixedpoint.decide(res["_engine"], res["_partner"], it["emb"], res["_rows"], res["depth"])
                it["fixed_point_test"] = {k: v for k, v in d.items() if k != "explicit_embeddings"}
                if d["status"] == "excluded":
                    notes.append(f"a match excluded by its fixed points: {d['reason']}")
                    continue
            kept.append(c)
        classes = kept
    return classes, notes


def _dim(key):
    if key == "U1":
        return 1
    from ..affine import root_data
    series, n, _ = _partner.parse_block(key)
    return root_data(series, n).dim


def _gluing(index, entry, identified):
    out = {"argument": "gluing", "partner": {k: entry[k] for k in ("host", "blocks", "generators")}}
    res = analyse(index, entry, identified)
    out["certificate"] = res["certificate"]
    if not res["certificate"]["certified"]:
        return {**out, "status": "open", "why": "the partner is not certified: " + res["certificate"].get("reason", "")}
    t9 = [it["table9"] for it in res["matches"] + res["unanalysed"] if it["table9"] and not entry.get("classes")]
    out.update(n_embeddings=res["n_embeddings"], outcomes=res["outcomes"],
               matches=[_describe(it) for it in res["matches"]], unanalysed=[_describe(it) for it in res["unanalysed"]],
               uniqueness=entry["uniqueness"])
    if t9:
        return {**out, "status": "open",
                "why": f"a Cartan datum of the shape {t9[0]} of Minchenko's Table 9 is not resolved"}
    classes, notes = _classes(index, entry, res)
    out["notes"] = notes
    if entry.get("classes", {}).get("caveat"):
        out["caveat"] = entry["classes"]["caveat"]
    n = len(classes)
    if n == 0:
        return {**out, "status": "open", "why": "CONTRADICTION: no embedding reproduces the candidate"}
    if n == 1 and identified:
        return {**out, "status": "classified", "n_voas": 1}
    # several classes: the realizations of data/identifications.json give as many VOAs, pairwise non-isomorphic by their
    # weight-one Lie algebras with levels (voaclass.identify.verify_two, Lemma "claut"); the weight-one algebras known here
    # (a resolved Table 9 datum, so(32)) must be among theirs
    from .. import identify
    v1 = []
    for c in classes:
        it = c["item"]
        if c["weight_one"]:
            v1.append(sorted(c["weight_one"]))
        elif it["emb"]["host"] == "D16+":
            v1.append(so32_weight_one(it["emb"]["_rep"]))
        else:
            v1.append(None)
    out["weight_one"] = v1
    try:
        two = identify.verify_two(index)
    except KeyError:
        return {**out, "status": "open", "why": f"at most {n} VOAs; no list of realizations to show that they exist"}
    theirs = sorted(sorted(r["weight_one"].split(" + ")) for r in two["realizations"])
    known = [x for x in v1 if x]
    out["realizations"] = [{k: r[k] for k in ("description", "weight_one", "identified")} for r in two["realizations"]]
    if two["verified"] and len(theirs) == n and all(known.count(x) <= theirs.count(x) for x in known):
        return {**out, "status": "classified", "n_voas": n,
                "distinct": "%d realizations, weight-one Lie algebras %s" % (n, "; ".join(r["weight_one"]
                                                                                       for r in two["realizations"]))}
    return {**out, "status": "open", "why": f"at most {n} VOAs; the realizations do not account for them"}


def so32_weight_one(rep):
    """The simple ideals of the centralizer in so(32) of the image of an orthogonal representation, with their levels
    (Dynkin indices in so(32), whose vector representation has index 2) as block keys, and "U1" per abelian dimension.
    A real irreducible of dimension d and multiplicity m gives so(m), under which the vector of so(32) is d copies of the
    vector of so(m): index d (so(3) = sl2 with the spin-1 representation: 2d; so(4) = 2 sl2: d each; so(5) = B2, so(6)
    = A3: d); a pair rho + rho^* of complex ones gives gl(m) = sl(m) (d (C^m + C^m*): index d) + u(1); a quaternionic one
    of multiplicity m gives sp(m/2) (d copies of its fundamental: index d/2 times the index of the fundamental)."""
    from ..gluing.so32 import Irrep
    out = []

    def so(m, d):
        if m == 2:
            out.append("U1")
        elif m == 3:
            out.append(f"A1,{2 * d}")
        elif m == 4:
            out.extend([f"A1,{d}", f"A1,{d}"])
        elif m == 5:
            out.append(f"B2,{d}")
        elif m == 6:
            out.append(f"A3,{d}")
        elif m >= 7:
            out.append(f"{'B' if m % 2 else 'D'}{m // 2},{d}")
    for item in rep:
        if item[0] == "trivial":
            so(item[1], 1)
            continue
        p, m, dfac = item
        if dfac == 2:
            if m >= 2:
                out.append(f"A{m - 1},{p.dim}")
            out.append("U1")
        elif p.fs > 0:
            so(m, p.dim)
        else:
            # sp(m/2) on the m-dimensional fundamental tensored with the d-dimensional quaternionic irreducible: the
            # vector of so(32) restricts to d copies of the fundamental, of index 1 each (C_n, long roots of norm 2)
            r = m // 2
            idx = F(p.dim) * Irrep("C", r, (1,) + (0,) * (r - 1)).index / 2 if r >= 2 else F(p.dim, 2)
            out.append(f"{'C' if r >= 2 else 'A'}{r},{idx}")
    return sorted(out)


def _key_copy(d, shift=0, keep=None):
    items = sorted((f - shift, idx, cr) for f, (idx, cr) in d.items() if keep is None or f in keep)
    vecs = [v for _, _, cr in items for v in cr]
    can = e8.canonical(vecs) if vecs else ()
    return tuple((f, idx, len(cr)) for f, idx, cr in items), tuple(tuple(int(x) for x in v) for v in can)


def _restriction_key(emb, shift=0, keep=None):
    """The W(E8) (resp. W(E8) x W(E8) and exchange) class of the Cartan datum of the factors `keep` (all: None), with
    the factor numbers shifted by `shift`."""
    if emb["host"] == "E8":
        crs = emb["coroots"][shift:] if keep is None else [emb["coroots"][f] for f in sorted(keep)]
        return tuple(tuple(int(x) for x in v) for v in e8.canonical([v for cr in crs for v in cr]))
    return tuple(sorted([_key_copy(emb["a"], shift, keep), _key_copy(emb["b"], shift, keep)]))


def _alternative(index, entry, identified):
    """Theorems A, A', B, B' for the admissible algebras they decide; the others are excluded by the joint Cartan data."""
    from . import current
    T = current.classify(index)
    per = T.get("per_algebra") or []
    if not per:
        return {"argument": "alternative", "status": "open", "why": "no admissible algebra list: " + T.get("why", "")}
    decided = [r for r in per if r["status"] == "classified"]
    undecided = [r for r in per if r["status"] != "classified"]
    cand = data.candidate(index)
    rows = gluing.candidate_rows(cand)
    prt = _partner.Partner(entry["blocks"], entry["generators"])
    cert = _partner.certify(prt, cand["atlas_id"], cand["c"], entry["host"])
    out = {"argument": "alternative", "partner": {k: entry[k] for k in ("host", "blocks", "generators")}, "certificate":
           {k: cert[k] for k in ("certified", "c_W", "bijection", "reason") if k in cert},
           "decided": [{"algebra": r["algebra"], "theorem": r.get("theorem"), "n_classes": r["n_classes"]}
                       for r in decided]}
    if not cert["certified"]:
        return {**out, "status": "open", "why": "the partner is not certified"}
    TW = list(prt.targets)
    joint = {}
    for r in undecided:
        alg = list(r["algebra"])
        if any(not a[0].isupper() or a.startswith("U") for a in alg):
            return {**out, "status": "open", "why": f"{alg}: an abelian part is not treated"}
        ta = list(_partner.Partner(alg, []).targets)
        if entry["host"] == 8:
            js = list(gluing.e8_embeddings(ta + TW))
        else:
            js = list(gluing.e16_embeddings(ta + TW)) + list(gluing.d16_embeddings(ta + TW))
        joint["+".join(alg)] = (len(ta), js)
    # the partner's matching data, in the hosts where a joint datum lies (a joint datum in so(32) counts as a possible
    # realization without analysis)
    hosts = {e["host"] for _, js in joint.values() for e in js} - {"D16+"}
    matched = set()
    if hosts:
        N1, _ = gluing.depths(prt, rows)
        eng = gluing._Engine(TW)
        embs, _ = embeddings(TW, entry["host"], cand["n_1"], hosts=tuple(hosts))
        for emb in embs:
            r = gluing.analyse_embedding(eng, prt, emb, rows, list(range(1, N1 + 1)))
            if r["outcome"] == "match":
                matched.add(_restriction_key(emb))
    excluded = {}
    for name, (k, js) in joint.items():
        hits = sum(1 for emb in js if emb["host"] == "D16+" or
                   _restriction_key(emb, shift=k, keep=set(range(k, k + len(TW)))) in matched)
        excluded[name] = {"joint_cartan_data": len(js), "restricting_to_a_matching_partner_datum": hits}
    out["alternatives"] = excluded
    if any(v["restricting_to_a_matching_partner_datum"] for v in excluded.values()):
        return {**out, "status": "open",
                "why": "an alternative algebra has a joint Cartan datum that reproduces the candidate"}
    n = sum(r["n_classes"] for r in decided)
    exact = all(r.get("exact", True) for r in decided)
    if n == 1 and identified or exact and n:
        return {**out, "status": "classified", "n_voas": n}
    return {**out, "status": "open", "why": f"at most {n} VOAs"}


def classify(index, identified=True):
    """The gluing classification of candidate `index` (group G): {"status": "classified" | "open", "n_voas", "why",
    "argument", ...}.  Candidates without an entry in data/partners.json, or with a host of central charge 24 (another
    family), are "open"."""
    t0 = time.time()
    entry = partner(index)
    if entry is None:
        return {"status": "open", "why": "no partner in data/partners.json", "seconds": 0.0}
    if entry["argument"] not in ARGUMENTS or entry["host"] not in (8, 16):
        return {"status": "open", "why": f"argument {entry['argument']} with a host of central charge {entry['host']} "
                                         "is not treated here", "seconds": 0.0}
    fn = _gluing if entry["argument"] == "gluing" else _alternative
    res = fn(index, entry, identified)
    res["seconds"] = round(time.time() - t0, 2)
    return res
