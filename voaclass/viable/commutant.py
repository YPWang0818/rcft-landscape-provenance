"""Gluing and the commutant test of stage B (doc/stage-b-viable.md).

Gluing principle (the hypothesis of stage A's gluing test: the datum determines its modular category, so a VOA V on the datum
and a partner W on the complex conjugate datum at central charge 24 - c glue): U = (+)_a V_a (x) W_pi(a) is a holomorphic
VOA of central charge 24 for a matching pi of the simple objects with the modules of W, known up to an automorphism of the
datum.  Its character is J + N with N = dim U_1 on Schellekens' list.

Commutant test.  Let W be a conformal extension of the affine VOA L_g~(k), g~ = W_1 semisimple (voaclass.viable.partners).
Then g~ sits in U_1 with the levels as Dynkin indices, U_1 is one of the 69 semisimple algebras of the list, and
    U_1 = V_1 (+) g~ (+) (+)_{a != 0} (V_a)_{1 - x} (x) (W_pi(a))_x,      x = the weights with both factors positive.
The states of W_pi(a) of weight x < 1 lie in L_g~(lambda) with Sugawara weight exactly x (W is a conformal extension), so as a
g~-module U_1 has n_1(V) singlets (g~ has none: semisimple), one adjoint of each simple factor from g~ itself, and in
Sugawara weight x the dimension
    m(x) = sum over a != 0 and n, m' >= 0 with h_a + n + h~_pi(a) + m' = 1, h~ + m' = x of a_{a,n} b_{pi(a),m'}.
The candidate is excluded by W when, for every matching pi that glues, no host U_1 and no homomorphism g~ -> U_1
(voaclass.viable.embeddings) gives these numbers.  The list of homomorphisms into an exceptional factor is a superset, so the
test stays sound; a survivor that needs a "lattice" option is flagged.

    matchings(datum, R, rows_true, partner, auts) -> [(automorphism, pi, N)] that glue
    targets(R, rows_true, partner, pi)           -> (n_1, {x: m(x)})
    attainable(algebra, weights)                 -> {host: {(n_sing, m items): kinds}}  (cached per partner algebra)
    test(vector, partner)                        -> {"excluded": bool, ...}
"""
import itertools
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache

from ..stage_a import partners as stage_a_partners
from . import embeddings as E
from . import lie

SCHELLEKENS_DIMS = stage_a_partners.SCHELLEKENS_DIMS
GLUE_LEVELS = 7


def matchings(datum, R, rows_true, partner, auts, levels=GLUE_LEVELS, host_c=24, glue_check=True):
    """The matchings (automorphism, pi, N) whose glued character is 1 q^-1 + N + 196884 q + ... with N on the list (levels
    0..6 of the vector, as in stage A); for hosts of central charge 8 and 16 the glued character must be the character
    of V_E8, resp. V_E8^2 (j^{1/3}, j^{2/3}), N = its q^1 coefficient.  None when no matching has integral weight sums."""
    r = datum.rank
    row_of = {}
    for j, a in enumerate(R.reps):
        row_of[a] = j
        row_of[R.conj[a]] = j
    ph = [F(x) for x in partner["h"]]
    prow = partner["rows"]
    base = partner["row_map"]
    J = stage_a_partners.j_series(12)
    out, tested = [], False
    for sigma in auts:
        pi = [None] * r
        for m in range(r):
            pi[sigma[base[m]]] = m
        ks = []
        for a in range(r):
            k = R.h[row_of[a]] + ph[pi[a]]
            if k.denominator != 1:
                break
            ks.append(int(k))
        if len(ks) < r:
            continue
        n_max = min(ks[a] + min(levels, len(rows_true[row_of[a]]), len(prow[pi[a]])) - 1 for a in range(r))
        g = [0] * (n_max + 1)
        for a in range(r):
            x, y, ka = rows_true[row_of[a]][:levels], prow[pi[a]], ks[a]
            for n, xv in enumerate(x):
                for m, yv in enumerate(y):
                    if n + m + ka <= n_max:
                        g[n + m + ka] += int(xv) * int(yv)
        if not glue_check:                          # only the integrality of the weights (a weaker, still sound, filter)
            tested = True
            out.append((list(sigma), pi, None))
            continue
        if len(g) < 4:
            continue
        tested = True
        if host_c == 24:
            good = g[0] == 1 and all(g[i] == J[i] for i in range(2, len(g))) and g[1] in SCHELLEKENS_DIMS
        else:
            good = g == _e8_power(host_c // 8, len(g))
        if good:
            out.append((list(sigma), pi, g[1]))
    return out if tested else None


@lru_cache(maxsize=None)
def _e8_power(k, n):
    """The first n coefficients of ch V_E8^k = (E_4 / eta^8)^k q^{k/3}: the vacuum character of E8,1 to the power k."""
    from ..moments.series import mul
    one = list(lie.vacuum("E8", 1, n - 1))
    out = [1] + [0] * (n - 1)
    for _ in range(k):
        out = mul(out, one, n - 1)
    return [int(x) for x in out]


def targets(R, rows_true, partner, pi):
    """(n_1(V), {x: m(x)}) for the matching pi."""
    row_of = {}
    for j, a in enumerate(R.reps):
        row_of[a] = j
        row_of[R.conj[a]] = j
    ph = [F(x) for x in partner["h"]]
    prow = partner["rows"]
    m = Counter()
    for a in range(1, len(pi)):
        row = rows_true[row_of[a]]
        ha = R.h[row_of[a]]
        for n, xv in enumerate(row):
            if ha + n >= 1 or not xv:
                continue
            for mm, yv in enumerate(prow[pi[a]]):
                x = ph[pi[a]] + mm
                if ha + n + x == 1 and yv:
                    m[x] += int(xv) * int(yv)
    return int(rows_true[0][1]), dict(m)


# ---------------------------------------------------------------------------------------------------------------------
# what the hosts can give
# ---------------------------------------------------------------------------------------------------------------------

def _sugawara(algebra, hws):
    out = F(0)
    for (name, k), hw in zip(algebra, hws):
        if hw is None:
            continue
        rd = lie.root(name)
        lam = rd.weight(hw)
        lr = tuple(a + 2 * b for a, b in zip(lam, rd.rho))
        out += rd.inner(lam, lr) / (2 * (k + rd.h_dual))
    return out


@lru_cache(maxsize=None)
def _dimension(name, hw):
    from .. import affine
    return affine.weyl_dimension(lie.root(name), hw)


def _profile(algebra, content, option, allowed):
    """(n_sing, Counter m, adjoint-present bits) of one option, in the global positions; None when an irreducible has a
    Sugawara weight that no module of W offers (or >= 1)."""
    sing, m, adj = 0, Counter(), 0
    for local, mult in option.irreps:
        hws = [None] * len(algebra)
        for (a, _), hw in zip(content, local):
            hws[a] = hw
        if all(h is None for h in hws):
            sing += mult
            continue
        dim = 1
        for (name, _), hw in zip(algebra, hws):
            if hw is not None:
                dim *= _dimension(name, hw)
        nz = [a for a, h in enumerate(hws) if h is not None]
        if len(nz) == 1 and hws[nz[0]] == E.adjoint_hw(algebra[nz[0]][0]):
            adj |= 1 << nz[0]
        x = _sugawara(algebra, hws)
        if (x >= 1 if allowed is None else x not in allowed) and not (len(nz) == 1 and hws[nz[0]] == E.adjoint_hw(algebra[nz[0]][0])):
            return None
        m[x] += mult * dim
    return sing, m, adj


def _splits(algebra, groups, a):
    """The ways factor a reaches its level: tuples of (group, index j, copies t) with sum j K_g t = k_a."""
    name, k = algebra[a]
    cand = []
    for g, (G, K, cnt) in enumerate(groups):
        for j in range(1, k // K + 1):
            if E.options(G, ((name, j),)):
                cand.append((g, j, K, cnt))
    out = []

    def rec(i, left, chosen, used):
        if left == 0:
            out.append(tuple(chosen))
            return
        if i == len(cand):
            return
        g, j, K, cnt = cand[i]
        rec(i + 1, left, chosen, used)
        for t in range(1, cnt - used.get(g, 0) + 1):
            if j * K * t > left:
                break
            u = dict(used)
            u[g] = u.get(g, 0) + t
            rec(i + 1, left - j * K * t, chosen + [(g, j, t)], u)
    rec(0, k, [], {})
    return out


def _distribute(classes, t):
    """Ways to choose t copies from content classes {content: count}: list of {content: number chosen}."""
    items = list(classes.items())
    out = []

    def rec(i, left, chosen):
        if left == 0:
            out.append(dict(chosen))
            return
        if i == len(items):
            return
        c, n = items[i]
        for x in range(0, min(n, left) + 1):
            if x:
                chosen[c] = x
            rec(i + 1, left - x, chosen)
            chosen.pop(c, None)
    rec(0, t, {})
    return out


def host_profiles(algebra, host, allowed):
    """{(n_sing, sorted m items): set of kinds} over every homomorphism algebra -> host (levels = Dynkin index x level)."""
    groups = []
    for G, K in host:
        for g in groups:
            if g[0] == G and g[1] == K:
                g[2] += 1
                break
        else:
            groups.append([G, K, 1])
    groups = [tuple(g) for g in groups]
    n = len(algebra)
    states = set()
    start = tuple(frozenset({(): g[2]}.items()) for g in groups)

    def subs_of(content):
        return tuple((algebra[a][0], j) for a, j in content)

    def rec(a, state):
        if a == n:
            states.add(state)
            return
        for split in _splits(algebra, groups, a):
            # apply the split group by group
            partial = [dict(s) for s in state]
            choices = []
            for g, j, t in split:
                choices.append([(g, j, d) for d in _distribute(partial[g], t)])
            for combo in itertools.product(*choices):
                new = [Counter(dict(s)) for s in partial]
                ok = True
                for g, j, d in combo:
                    for c, x in d.items():
                        if new[g][c] < x:
                            ok = False
                            break
                        new[g][c] -= x
                        if not new[g][c]:
                            del new[g][c]
                        nc = tuple(sorted(c + ((a, j),)))
                        if not E.options(groups[g][0], subs_of(nc)):
                            ok = False
                            break
                        new[g][nc] += x
                    if not ok:
                        break
                if ok:
                    rec(a + 1, tuple(frozenset(s.items()) for s in new))
    rec(0, start)
    out = {}
    full = (1 << n) - 1
    for state in states:
        # every copy: the profiles of its options; combine by a sumset.  The flag: reachable without a "lattice" option.
        acc = {(0, (), 0): True}
        for g, s in enumerate(state):
            G = groups[g][0]
            for content, count in s:
                profs = []
                if not content:
                    profs.append(((lie.info(G)[0], Counter(), 0), True))
                else:
                    for o in E.options(G, subs_of(content)):
                        p = _profile(algebra, content, o, allowed)
                        if p is not None:
                            profs.append((p, o.kind != "lattice"))
                for _ in range(count):
                    nxt = {}
                    for (sg, mm, ad), ex in acc.items():
                        for (s2, m2, a2), ex2 in profs:
                            M = Counter(dict(mm))
                            M.update(m2)
                            key = (sg + s2, tuple(sorted(M.items())), ad | a2)
                            nxt[key] = nxt.get(key, False) or (ex and ex2)
                    acc = nxt
        for (sg, mm, ad), ex in acc.items():
            if ad != full:
                continue
            M = Counter(dict(mm))
            for a, (name, k) in enumerate(algebra):
                dim, h = lie.info(name)
                M[F(h, k + h)] -= dim
            key = (sg, tuple(sorted((x, v) for x, v in M.items() if v)))
            out[key] = out.get(key, False) or ex
    return out


_CACHE = {}


SMALL_HOSTS = {8: [("E8,1", [("E8", 1)])], 16: [("E8,1^2", [("E8", 1), ("E8", 1)]), ("D16,1", [("D16", 1)])]}


def attainable(algebra, allowed, host_c=24):
    """{host label: {(n_sing, m items): exact}} for the partner algebra (cached); host_c = 24 (the 69 semisimple algebras of
    Schellekens' list), 16 (E8,1^2, D16,1: V_E8^2 and V_D16+) or 8 (E8,1: V_E8)."""
    key = (tuple(algebra), None if allowed is None else frozenset(allowed), host_c)
    if key not in _CACHE:
        res = {}
        for label, host in (E.hosts() if host_c == 24 else SMALL_HOSTS[host_c]):
            if sum(lie.info(n)[0] for n, _ in algebra) > sum(lie.info(n)[0] for n, _ in host):
                continue
            prof = host_profiles(list(algebra), host, allowed)
            if prof:
                res[label] = prof
        _CACHE[key] = res
    return _CACHE[key]


# ---------------------------------------------------------------------------------------------------------------------
# one vector against one partner
# ---------------------------------------------------------------------------------------------------------------------

def allowed_weights(partner):
    """The weights x < 1 of the states of the non-vacuum modules of W (the Sugawara weights an irreducible may have)."""
    out = set()
    for j, (h, row) in enumerate(zip(partner["h"], partner["rows"])):
        h = F(h)
        if h == 0:
            continue
        for m, v in enumerate(row):
            if v and h + m < 1:
                out.add(h + m)
    return frozenset(out)


def test(datum, R, rows_true, partner, auts, algebra, host_c=24, glue_check=True):
    """The commutant test of one vector with one eligible partner (algebra = its [(name, level)]).
    {"excluded": bool, "matchings": [{"automorphism", "N", "n1", "m": {x: m(x)}, "hosts": [hosts that give the numbers],
     "exact": some host gives them without a lattice option}]}"""
    ms = matchings(datum, R, rows_true, partner, auts, host_c=host_c, glue_check=glue_check)
    if not ms:
        return {"excluded": None, "why": "no matching glues"}
    att = attainable(tuple(algebra), allowed_weights(partner), host_c)
    out = []
    for sigma, pi, N in ms:
        n1, m = targets(R, rows_true, partner, pi)
        key = (n1, tuple(sorted((x, v) for x, v in m.items() if v)))
        hosts = [h for h, prof in att.items() if key in prof]
        out.append({"automorphism": sigma, "N": N, "n1": n1, "m": {str(x): v for x, v in sorted(m.items())},
                    "hosts": hosts, "exact": any(att[h][key] for h in hosts)})
    return {"excluded": not any(x["hosts"] for x in out), "matchings": out,
            "lattice_only": any(x["hosts"] for x in out) and not any(x["exact"] for x in out)}
