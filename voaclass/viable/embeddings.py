"""Homomorphisms of a semisimple Lie algebra g~ = (+)_a g_a (levels k_a) into the weight-one Lie algebras U_1 of the holomorphic
VOAs of central charge 24 (the 69 semisimple entries of Schellekens' list), with the levels as Dynkin indices, and the
decomposition of U_1 under g~ (doc/stage-b-viable.md, "Commutant test").

A homomorphism g~ -> U_1 = (+)_b G_b (levels K_b) is a homomorphism into every simple factor G_b; the factor g_a acts on G_b
with a Dynkin index j_{a,b} >= 0, and the level of g_a in U is sum_b j_{a,b} K_b, which must be k_a.  The g~-module U_1 is the
sum over b of the adjoint of G_b restricted to the factors acting on it.

  classical G_b   a homomorphism into sl(N), so(N), sp(N) is a representation on the defining space of the right type, and
                  equivalent representations give conjugate homomorphisms (Malcev); every one is listed
                  (voaclass.classify.host24.representations).  The adjoint is V (x) V* - 1, Lambda^2 V, S^2 V.
  exceptional     the simple coroots h_{a,i} of the factors acting on G_b go to elements x_{a,i} of the coroot lattice of G_b
                  (they act with integer eigenvalues on every module) with (x_{a,i}, x_{a',l}) = delta_{a a'} j_a (h_{a,i},
                  h_{a,l}) (definition of the Dynkin index; distinct ideals are orthogonal), up to the Weyl group of G_b:
                  x_1 dominant, each next one dominant for the stabilizer of the previous ones (a standard parabolic subgroup),
                  which gives one tuple per orbit.  A tuple is kept when the projected weights of the adjoint (the roots and
                  rank(G) zeros) form an honest g~-module containing the adjoint of every factor.  Every homomorphism gives
                  such a tuple, so the list is COMPLETE; some tuples may not come from a homomorphism ("lattice"), unless all
                  x_{a,i} are coroots of G_b with the Gram matrix of a simple system, a regular subalgebra ("regular").

    options(host_factor, subs) -> [Option(weights decomposed: Counter {hw tuple: mult}, kind)]
        host_factor = name ("D16", "E8"), subs = ((name, index), ...)
"""
import itertools
import math
from collections import Counter, namedtuple
from fractions import Fraction as F
from functools import lru_cache

from ..classify import host24
from ..gluing import so32
from ..gluing24 import schellekens as sch
from . import lie

Option = namedtuple("Option", "irreps kind")             # irreps: tuple of (hw tuple (None = trivial factor), multiplicity)


# ---------------------------------------------------------------------------------------------------------------------
# weights of modules of a semisimple algebra (a tuple of simple names), decomposition into irreducibles
# ---------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _wts(name, hw):
    return tuple(so32.weights(*lie.key(name), tuple(hw)).items())


def irrep_weights(names, hws):
    """Counter {concatenated Dynkin labels: multiplicity} of the irreducible module of highest weights hws (None: trivial)."""
    return Counter(dict(_irrep_weights(tuple(names), tuple(hws))))


@lru_cache(maxsize=200000)
def _irrep_weights(names, hws):
    per = []
    for n, hw in zip(names, hws):
        r = lie.root(n).rank
        per.append(((tuple([0] * r), 1),) if hw is None or not any(hw) else _wts(n, tuple(hw)))
    out = Counter()
    for combo in itertools.product(*per):
        w = tuple(x for mu, _ in combo for x in mu)
        out[w] += math.prod(m for _, m in combo)
    return tuple(out.items())


@lru_cache(maxsize=None)
def _height(names):
    """Coefficients c with (mu, rho) = sum c_i mu_i over the concatenated Dynkin labels (positive on simple roots)."""
    out = []
    for n in names:
        rd = lie.root(n)
        out += [rd.inner(rd.fund_weights[i], rd.rho) for i in range(rd.rank)]
    return tuple(out)


def split(names, hw):
    """Concatenated labels -> per-factor tuples (None for a zero factor)."""
    out, i = [], 0
    for n in names:
        r = lie.root(n).rank
        part = tuple(hw[i:i + r])
        out.append(part if any(part) else None)
        i += r
    return tuple(out)


def decompose(names, weights):
    """Counter {per-factor highest weights: multiplicity}, or None when `weights` is not the character of a module.

    Racah-Speiser (Brauer-Klimyk): the multiplicity of L(lambda) in a module M is sum_w eps(w) m_M(w(lambda + rho) - rho),
    i.e. every weight mu of M contributes eps(w) to lambda = w(mu + rho) - rho, w the element of the Weyl group making
    mu + rho dominant, and nothing when mu + rho is singular.  Exact (integers)."""
    spans, off = [], 0
    for n in names:
        r = lie.root(n).rank
        spans.append((off, r, _cartan(n)))
        off += r
    out = Counter()
    for w, m in weights.items():
        if not m:
            continue
        nu = [x + 1 for x in w]
        sign = 1
        singular = False
        for o, r, A in spans:
            while True:
                i = next((i for i in range(r) if nu[o + i] < 0), None)
                if i is None:
                    break
                v = nu[o + i]
                for j in range(r):                      # nu -= v alpha_i; the labels of alpha_i are <alpha_i, alpha_j^vee>
                    nu[o + j] -= v * A[j][i]
                sign = -sign
            if any(nu[o + i] == 0 for i in range(r)):
                singular = True
                break
        if singular:
            continue
        out[split(names, tuple(x - 1 for x in nu))] += sign * m
    out = Counter({k: v for k, v in out.items() if v})
    if any(v < 0 for v in out.values()):
        return None
    return out


# ---------------------------------------------------------------------------------------------------------------------
# classical host factors
# ---------------------------------------------------------------------------------------------------------------------

_KIND = {"A": "complex", "B": "orthogonal", "D": "orthogonal", "C": "symplectic"}


def _defining(name):
    s, n = name[0], int(name[1:])
    return sch.simple_data(s, n)[2]


@lru_cache(maxsize=None)
def _dual(name, hw):
    return so32.Irrep(*lie.key(name), hw).dual


def _classical(G, subs):
    names = tuple(n for n, _ in subs)
    target = tuple(F(j) for _, j in subs)
    kind = _KIND[G[0]]
    N = _defining(G)
    hsubs = tuple((n[0], int(n[1:])) if n not in lie.EXCEPTIONAL else (n[0], int(n[1])) for n in names)
    out = []
    for rep in host24.representations(hsubs, N, kind, target):
        if tuple(rep["index"]) != target:
            continue
        V = Counter()
        for key, m, typ in rep["parts"]:
            hws = tuple(None if k is None else tuple(k) for k in key)
            for w, k in irrep_weights(names, hws).items():
                V[w] += m * k
            if typ == "pair":
                dual = tuple(None if k is None else _dual(nm, tuple(k)) for nm, k in zip(names, key))
                for w, k in irrep_weights(names, dual).items():
                    V[w] += m * k
        zero = tuple(0 for _ in next(iter(V)))
        V[zero] += rep["trivial"]
        assert sum(V.values()) == N
        wl = [w for w, k in V.items() for _ in range(k)]
        adj = Counter()
        add = lambda u, v: tuple(a + b for a, b in zip(u, v))
        if kind == "complex":
            for u in wl:
                for v in wl:
                    adj[tuple(a - b for a, b in zip(u, v))] += 1
            adj[zero] -= 1
        else:
            for i in range(N):
                for j in range(i, N):
                    if i == j and kind == "orthogonal":
                        continue
                    adj[add(wl[i], wl[j])] += 1
        dec = decompose(names, adj)
        if dec is None:
            raise ArithmeticError(f"the adjoint of {G} is not a module of {names}")
        out.append(Option(tuple(sorted(dec.items(), key=str)), "classical"))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# exceptional host factors: the coroot lattice
# ---------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _cartan(name):
    rd = lie.root(name)
    g = rd.gram
    r = rd.rank
    return tuple(tuple(int(2 * g[i][j] / g[i][i]) for j in range(r)) for i in range(r))


@lru_cache(maxsize=None)
def _coroot_gram(name):
    rd = lie.root(name)
    g = rd.gram
    r = rd.rank
    return tuple(tuple(4 * g[i][j] / (g[i][i] * g[j][j]) for j in range(r)) for i in range(r))


@lru_cache(maxsize=None)
def lattice_vectors(name, norm):
    """Every x = sum n_i alpha_i^vee in the coroot lattice of G with (x, x) = norm (exact), as tuples n."""
    G = _coroot_gram(name)
    r = len(G)
    Gi = [[int(x) for x in row] for row in G]
    assert all(F(x).denominator == 1 for row in G for x in row)
    Gf = [[float(x) for x in row] for row in G]
    # Cholesky-type enumeration (Fincke-Pohst) with a safety margin; the norm is checked exactly
    import numpy as np
    L = np.linalg.cholesky(np.array(Gf))          # G = L L^T; x^T G x = |L^T x|^2
    U = L.T
    out = []
    bound = float(norm) + 1e-6
    n = [0] * r

    def rec(i, partial):
        # coordinates i..r-1 of U n: sum_{j >= i} U[i][j] n_j; fix n_{r-1}, ..., n_0
        if i < 0:
            if sum(n[a] * Gi[a][b] * n[b] for a in range(r) for b in range(r) if n[a] and n[b]) == norm:
                out.append(tuple(n))
            return
        s = sum(U[i][j] * n[j] for j in range(i + 1, r))
        rest = bound - partial
        if rest < 0:
            return
        w = math.sqrt(rest) / U[i][i]
        c = -s / U[i][i]
        for v in range(math.ceil(c - w - 1e-9), math.floor(c + w + 1e-9) + 1):
            n[i] = v
            t = U[i][i] * v + s
            rec(i - 1, partial + t * t)
        n[i] = 0
    rec(r - 1, 0.0)
    return tuple(out)


@lru_cache(maxsize=None)
def dominant_vectors(name, norm):
    """The dominant x (<alpha_i, x> = p_i >= 0) of the coroot lattice with (x, x) = norm: p runs over the non-negative integer
    vectors with p^T Omega p = norm, Omega = the Gram matrix of the fundamental coweights (positive entries), and x must lie in
    the coroot lattice (n = (A^T)^-1 p integral)."""
    import sympy
    A = _cartan(name)
    r = len(A)
    At = sympy.Matrix(r, r, lambda i, k: A[k][i])
    Ati = At.inv()
    G = sympy.Matrix(r, r, lambda i, j: sympy.Rational(_coroot_gram(name)[i][j].numerator, _coroot_gram(name)[i][j].denominator))
    Om = Ati.T * G * Ati                                   # x = Ati p in coroot coordinates; (x, x) = p^T Om p
    Omf = [[F(int(sympy.fraction(Om[i, j])[0]), int(sympy.fraction(Om[i, j])[1])) for j in range(r)] for i in range(r)]
    assert all(x > 0 for row in Omf for x in row)
    Atf = [[F(int(sympy.fraction(Ati[i, j])[0]), int(sympy.fraction(Ati[i, j])[1])) for j in range(r)] for i in range(r)]
    out = []
    p = [0] * r

    def rec(i, val):
        if i == r:
            if val == norm:
                n = [sum(Atf[a][b] * p[b] for b in range(r)) for a in range(r)]
                if all(x.denominator == 1 for x in n):
                    out.append(tuple(int(x) for x in n))
            return
        v = 0
        while True:
            p[i] = v
            # val + contribution of p_i given p_0..p_i (later ones >= 0 only add)
            add = Omf[i][i] * v * v + 2 * v * sum(Omf[i][j] * p[j] for j in range(i))
            if val + add > norm:
                break
            rec(i + 1, val + add)
            v += 1
        p[i] = 0
    rec(0, F(0))
    return tuple(out)


def _pair(name, x):
    """<alpha_i, x> for the simple roots alpha_i (x in the coroot basis)."""
    A = _cartan(name)
    r = len(A)
    return tuple(sum(x[k] * A[k][i] for k in range(r)) for i in range(r))


@lru_cache(maxsize=None)
def _roots_pairing(name):
    """The roots (positive and negative) as coefficient tuples."""
    rd = lie.root(name)
    pos = [tuple(int(c) for c in b) for b in rd.pos_roots]
    return tuple(pos + [tuple(-c for c in b) for b in pos])


@lru_cache(maxsize=None)
def _is_coroot(name, x):
    """Is x (coroot basis) a coroot of G?"""
    rd = lie.root(name)
    g = rd.gram
    r = rd.rank
    for b in _roots_pairing(name):
        nb = sum(b[i] * g[i][j] * b[j] for i in range(r) for j in range(r))
        # beta^vee = 2 beta / (beta, beta) = sum b_i (alpha_i, alpha_i)/(beta, beta) alpha_i^vee
        cv = tuple(F(b[i]) * g[i][i] / nb for i in range(r))
        if cv == tuple(F(v) for v in x):
            return True
    return False


def _exceptional(G, subs):
    names = tuple(n for n, _ in subs)
    targets = []                                          # the simple coroots of the subalgebra with their indices
    for a, (n, j) in enumerate(subs):
        Gs = _coroot_gram(n)
        targets.append((a, j, Gs))
    flat = [(a, i) for a, j, Gs in targets for i in range(len(Gs))]
    order = list(flat)                                     # the order of the Dynkin labels
    flat.sort(key=lambda ai: -targets[ai[0]][1] * targets[ai[0]][2][ai[1]][ai[1]])   # the largest norm first (dominant)
    gram = {}
    for (a, i) in flat:
        for (b, l) in flat:
            gram[(a, i), (b, l)] = targets[a][1] * targets[a][2][i][l] if a == b else F(0)
    import numpy as np
    Gc = _coroot_gram(G)
    rG = len(Gc)
    assert all(x.denominator == 1 for row in Gc for x in row) and all(F(v).denominator == 1 for v in gram.values())
    Gi = np.array([[int(x) for x in row] for row in Gc], dtype=np.int64)
    Ai = np.array(_cartan(G), dtype=np.int64)
    found = []
    cache = {}

    def table(norm):
        if norm not in cache:
            V = np.array(lattice_vectors(G, norm), dtype=np.int64).reshape(-1, rG)
            cache[norm] = (V, V @ Ai, V @ Gi)        # vectors, pairings <alpha_i, x>, Gram products
        return cache[norm]

    def rec(t, xs, J):
        if t == len(flat):
            pos = {ai: q for q, ai in enumerate(flat)}
            found.append(tuple(tuple(int(v) for v in xs[pos[ai]]) for ai in order))
            return
        key = flat[t]
        if t == 0:
            V = np.array(dominant_vectors(G, int(gram[key, key])), dtype=np.int64).reshape(-1, rG)
            P, GV = V @ Ai, V @ Gi
        else:
            V, P, GV = table(int(gram[key, key]))
        if not len(V):
            return
        mask = np.ones(len(V), dtype=bool)
        if J:
            mask &= (P[:, list(J)] >= 0).all(axis=1)
        for u in range(t):
            mask &= GV @ xs[u] == int(gram[key, flat[u]])
        for q in np.nonzero(mask)[0]:
            rec(t + 1, xs + [V[q]], tuple(i for i in J if P[q, i] == 0))
    rec(0, [], tuple(range(rG)))
    out, seen = [], set()
    roots = _roots_pairing(G)
    sl2s = _sub_sl2(names)
    for xs in found:
        if not all(_jm_ok(G, tuple(sum(c * x[k] for c, x in zip(coef, xs)) for k in range(rG))) for coef in sl2s):
            continue
        prs = [_pair(G, x) for x in xs]
        W = Counter()
        for b in roots:
            W[tuple(sum(b[k] * pr[k] for k in range(rG)) for pr in prs)] += 1
        W[tuple(0 for _ in xs)] += rG
        dec = decompose(names, W)
        if dec is None:
            continue
        ok = all(dec.get(tuple(tuple(_adjoint_hw(n)) if u == a else None for u, n in enumerate(names)), 0) >= 1
                 for a in range(len(names)))
        if not ok:
            continue
        regular = all(_is_coroot(G, x) for x in xs)
        # a single sl_2 in E6, E7, E8: the characteristic determines it up to conjugacy and is checked exactly (nilpotent)
        sl2 = names == ("A1",) and G in ("E6", "E7", "E8")
        item = Option(tuple(sorted(dec.items(), key=str)), "regular" if regular else ("sl2" if sl2 else "lattice"))
        if item.irreps in seen:
            if item.kind != "lattice":
                out = [o if o.irreps != item.irreps else item for o in out]
            continue
        seen.add(item.irreps)
        out.append(item)
    return out


@lru_cache(maxsize=None)
def _sub_sl2(names):
    """Characteristics of sl_2 subalgebras of the subalgebra, as integer combinations of its simple coroots (concatenated):
    the coroot of every positive root of every factor, and the principal sl_2 (2 rho^vee) of every factor."""
    out = []
    off = 0
    total = sum(lie.root(n).rank for n in names)
    for n in names:
        rd = lie.root(n)
        r = rd.rank
        g = rd.gram
        for b in rd.pos_roots:
            nb = sum(b[i] * g[i][j] * b[j] for i in range(r) for j in range(r))
            cv = [F(b[i]) * g[i][i] / nb for i in range(r)]        # beta^vee in simple coroots
            assert all(x.denominator == 1 for x in cv)
            v = [0] * total
            for i in range(r):
                v[off + i] = int(cv[i])
            out.append(tuple(v))
        # 2 rho^vee = sum over positive roots of the coroots
        v = [0] * total
        for b in rd.pos_roots:
            nb = sum(b[i] * g[i][j] * b[j] for i in range(r) for j in range(r))
            for i in range(r):
                v[off + i] += int(F(b[i]) * g[i][i] / nb)
        out.append(tuple(v))
        off += r
    return tuple(out)


def _jm_ok(G, x):
    """Necessary condition for x (coroot coordinates) to be the characteristic of an sl_2 subalgebra of G: its dominant Weyl
    conjugate is one of the characteristics of voaclass.viable.nilpotent (E6, E7, E8: exactly the characteristics), or
    has all labels <alpha_i, x> in {0, 1, 2} (Dynkin; F4, G2)."""
    x = list(x)
    A = _cartan(G)
    r = len(A)
    for _ in range(10000):
        p = [sum(x[k] * A[k][i] for k in range(r)) for i in range(r)]
        i = next((i for i in range(r) if p[i] < 0), None)
        if i is None:
            if G in ("E6", "E7", "E8"):
                from .nilpotent import characteristics
                return tuple(p) in characteristics(G)
            return all(0 <= v <= 2 for v in p)
        x[i] -= p[i]
    raise RuntimeError("no dominant conjugate found")


@lru_cache(maxsize=None)
def _adjoint_hw(name):
    rd = lie.root(name)
    A = _cartan(name)
    theta = max(rd.pos_roots, key=sum)
    return tuple(sum(theta[i] * A[j][i] for i in range(rd.rank)) for j in range(rd.rank))


@lru_cache(maxsize=None)
def options(G, subs):
    """The g~-modules adj(G)|: list of Option for the factors subs = ((name, Dynkin index), ...) acting on G."""
    if sum(lie.root(n).rank for n, _ in subs) > lie.root(G).rank or sum(lie.info(n)[0] for n, _ in subs) > lie.info(G)[0]:
        return ()
    if G in lie.EXCEPTIONAL:
        return tuple(_exceptional(G, subs))
    return tuple(_classical(G, subs))


def adjoint_hw(name):
    return _adjoint_hw(name)


# ---------------------------------------------------------------------------------------------------------------------
# the hosts
# ---------------------------------------------------------------------------------------------------------------------

def hosts():
    """[(label, [(name, level)])] for the 69 semisimple entries of Schellekens' list."""
    out = []
    for alg in sch.SCHELLEKENS_LIST:
        if not alg:
            continue
        factors, abelian = sch.parse(alg)
        if abelian or not factors:
            continue
        out.append((alg, [(f"{s}{n}", k) for s, n, k in factors]))
    return out
