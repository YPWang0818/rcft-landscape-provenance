"""The a priori bound B of the multimodular certificate (certificate.Engine.pairing_bound), against brute force on a small lattice:
every number (r's, zeta r 1) of the proposition (s in an integral basis of h-perp, or an extra source such as a lowered image),
scaled by the denominators of its letters, is at most B in every embedding of K -- also with a letter of weight 3 that is not
quasi-primary and lowering letters zeta (as for No. 269); the Gram bound against the exact invariant form; the h-perp basis exact;
the record check recomputes B and refuses a tampered record."""
import copy
from fractions import Fraction as F

import pytest

from voaclass.exotic import certificate
from voaclass.exotic.exact import Algebra, KVec
from voaclass.exotic.field import Field

G = [[2, -1], [-1, 2]]                # A_2
K = Field(-3)
WMAX = 3
Z0 = (0, 0)


def _vec(d):
    return KVec(K, {k: tuple(v) for k, v in d.items()})


def _letters():
    h = [_vec({(Z0, ((1, 0),)): (1, 0)})]                                     # alpha_1(-1) 1
    y = [_vec({(Z0, ((1, 1), (1, 0))): (1, 1), (Z0, ((2, 0),)): (0, 2), ((1, 0), ((1, 1),)): (3, -1)}),
         _vec({((1, 1), ((1, 0),)): (2, 1), ((-1, 0), ((1, 1),)): (1, 0), (Z0, ((1, 1), (1, 1))): (-1, 1)})]
    return h, y


def form(A, a, b):
    """The invariant form (a, b) = sum_l (-1)^wt(a) / l! ((L_1^l a)_(2 wt(a) - l - 1) b) (vacuum coefficient), exactly."""
    wt = A.vweight(a)
    om = A.conformal()
    acc, t, fact = K.zero(), a, 1
    for l in range(wt + 1):
        if t.iszero():
            break
        acc = K.add(acc, K.scale(A.vacuum(A.prod(t, 2 * wt - l - 1, b)), F((-1) ** wt, fact)))
        t = A.prod(om, 2, t)
        fact *= l + 1
    return acc


def _emax(x):
    return max(abs(z) for z in K.embeddings(x))


@pytest.fixture(scope="module")
def setup():
    h, y = _letters()
    A = Algebra(G, K, lmax=WMAX + 1)
    lets = [(dict(v.co), 1) for v in h] + [(dict(v.co), 2) for v in y]
    E = certificate.Engine(G, K, lets, WMAX)
    hp = certificate.hperp_integral(A, K, h, E.sector(0))
    return A, h, y, hp


def test_hperp_exact(setup):
    A, h, y, hp = setup
    assert hp["dim"] == 7 and hp["l1"] >= 1
    for _, co in hp["vectors"]:
        assert not any(form(A, h[0], KVec(K, co)))


def test_gram_entry_bound():
    """|(u, v)| for monomials u, v of V_w (the exact invariant form) never exceeds gram_entry_bound(G, w), with equality for w <= 2."""
    A = Algebra(G, K, lmax=7)
    assert form(A, KVec(K, {(Z0, ((1, 0),)): (1, 0)}), KVec(K, {(Z0, ((1, 1),)): (1, 0)})) == K.elem([1, 0])
    for w in range(1, 4):
        keys = A.keys(w)
        best = max(_emax(form(A, KVec(K, {u: (1, 0)}), KVec(K, {v: (1, 0)}))) for u in keys for v in keys)
        assert 0 < best <= certificate.gram_entry_bound(G, w)
        if w <= 2:
            assert best == certificate.gram_entry_bound(G, w)


def _raise(A, lets, rec, start):
    """All r v for raising words r in the letters (weights <= WMAX), from start = [(weight, vector, delta)], with the product of
    the deltas of the record's tables."""
    delta = {(e["i"], e["m"], e["k"]): e["delta"] for e in rec["entries"]}
    out = list(start)
    front = list(start)
    while front:
        new = []
        for w, v, d in front:
            for i, (t, g) in enumerate(lets):
                for m in range(w + g - 1 - WMAX, g - 1):
                    u = A.prod(t, m, v)
                    if not u.iszero():
                        new.append((w + g - m - 1, u, d * delta[(i, m, w)]))
        out += new
        front = new
    return out


def _brute(A, lets, rec, sources):
    """The largest scaled number |iota((r's, zeta r 1))| d_r d_r' over all words, and their count."""
    vac = KVec(K, {(Z0, ()): (1, 0)})
    Wside = [x for x in _raise(A, lets, rec, [(0, vac, 1)]) if x[0] >= 1]
    zeta = [(e["i"], e["m"], e["k"], e["delta"]) for e in rec["entries"] if e["zeta"]]
    for w, v, d in list(Wside):
        for i, m, k, dz in zeta:
            if k == w:
                z = A.prod(lets[i][0], m, v)
                if not z.iszero():
                    Wside.append((A.vweight(z), z, d * dz))
    Rside = _raise(A, lets, rec, sources)
    byw = {}
    for w, v, d in Wside:
        byw.setdefault(w, []).append((v, d))
    worst, count = 0.0, 0
    for w, u, d in Rside:
        for v, dv in byw.get(w, []):
            worst = max(worst, _emax(K.scale(form(A, u, v), d * dv)))
            count += 1
    return worst, count


def test_bound_covers_every_number(setup):
    A, h, y, hp = setup
    lets = [(t, 1) for t in h] + [(t, 2) for t in y]
    E = certificate.Engine(G, K, [(dict(t.co), g) for t, g in lets], WMAX)
    rec = E.pairing_bound([(1, hp["l1"], 1)])
    assert abs(certificate.check_bound_record(rec, G) - rec["log10_B"]) < 1e-12
    worst, count = _brute(A, lets, rec, [(1, KVec(K, co), 1) for _, co in hp["vectors"]])
    assert count > 1000 and 0 < worst <= 10 ** rec["log10_B"] * (1 + 1e-9)
    bad = copy.deepcopy(rec)
    for e in bad["entries"]:
        e["colsum"] *= 10
    with pytest.raises(AssertionError):
        certificate.check_bound_record(bad, G)


def test_bound_extra_source_and_zero_modes(setup):
    """An extra source x0 = n_(1) a of weight 2 (a a word of weight 3) and the zero modes x_(0) among the letters zeta."""
    A, h, y, hp = setup
    lets = [(t, 1) for t in h] + [(t, 2) for t in y]
    n = KVec(K, hp["vectors"][0][1])
    x0 = A.prod(n, 1, A.prod(y[0], 0, y[1]))
    assert not x0.iszero()
    xi = KVec(K, x0.co)                                                       # den * x0, integral
    l1 = max(sum(abs(K.embeddings(co)[e]) for co in xi.co.values()) for e in range(K.n))
    E = certificate.Engine(G, K, [(dict(t.co), g) for t, g in lets], WMAX)
    rec = E.pairing_bound([(1, hp["l1"], 1), (2, l1, x0.den)],
                          zeta=lambda g, m, k: (g >= 2 and m == g - 1 and k < WMAX) or (g == 1 and m == 0))
    certificate.check_bound_record(rec, G)
    worst, count = _brute(A, lets, rec, [(1, KVec(K, co), 1) for _, co in hp["vectors"]] + [(2, xi, 1)])
    assert count > 1000 and 0 < worst <= 10 ** rec["log10_B"] * (1 + 1e-9)


def test_bound_with_a_letter_that_is_not_quasi_primary(setup):
    """A letter X of weight 3 with L_1 X != 0 (as No. 269's), its raising modes on both sides and its modes X_(i), i >= 2, as
    letters zeta (lowering ones included)."""
    A, h, y, hp = setup
    om = A.conformal()
    X = KVec(K, A.prod(y[0], 0, y[1]).co)
    assert A.vweight(X) == 3 and not A.prod(om, 2, X).iszero()
    lets = [(t, 1) for t in h] + [(t, 2) for t in y] + [(X, 3)]
    E = certificate.Engine(G, K, [(dict(t.co), g) for t, g in lets], WMAX)
    rec = E.pairing_bound([(1, hp["l1"], 1)],
                          zeta=lambda g, m, k: (g == 2 and m == 1 and k < WMAX) or (g == 3 and m >= 2 and (k, m) != (WMAX, 2)))
    certificate.check_bound_record(rec, G)
    assert any(e["zeta"] and e["kt"] < e["k"] for e in rec["entries"])
    worst, count = _brute(A, lets, rec, [(1, KVec(K, co), 1) for _, co in hp["vectors"]])
    assert count > 1000 and 0 < worst <= 10 ** rec["log10_B"] * (1 + 1e-9)


def test_smoke_comparison(setup):
    """compare_bound_records: a run at a smaller w_max has the same norm entries."""
    A, h, y, hp = setup
    lets = [(dict(t.co), 1) for t in h] + [(dict(t.co), 2) for t in y]
    full = certificate.Engine(G, K, lets, WMAX).pairing_bound([(1, hp["l1"], 1)])
    smoke = certificate.Engine(G, K, lets, 2).pairing_bound([(1, hp["l1"], 1)])
    certificate.compare_bound_records(smoke, full)
    bad = copy.deepcopy(smoke)
    bad["entries"][-1]["delta"] *= 2
    with pytest.raises(AssertionError):
        certificate.compare_bound_records(bad, full)


def test_c_column_norms_equal_numpy(setup):
    """The column sums in C (c-src/colnorm, with and without the job loop in C) and the numpy reference give the same entries."""
    A, h, y, hp = setup
    X = KVec(K, A.prod(y[0], 0, y[1]).co)
    lets = [(dict(t.co), 1) for t in h] + [(dict(t.co), 2) for t in y] + [(dict(X.co), 3)]
    E = certificate.Engine(G, K, lets, WMAX)
    b = E.pairing_bound([(1, hp["l1"], 1)], engine="numpy")
    for eng in ("c", "cjobs"):
        a = E.pairing_bound([(1, hp["l1"], 1)], engine=eng)
        assert len(a["entries"]) == len(b["entries"]) > 20
        for e, f in zip(a["entries"], b["entries"]):
            assert (e["i"], e["m"], e["k"], e["kt"], e["delta"]) == (f["i"], f["m"], f["k"], f["kt"], f["delta"])
            assert abs(e["colsum"] - f["colsum"]) <= 1e-12 * max(1.0, f["colsum"])


def drop_largest_and_restate(rec):
    """A tampered record: the largest raising table into the top weight deleted and B restated from the rest."""
    import copy as _copy
    bad = _copy.deepcopy(rec)
    top = [e for e in bad["entries"] if e["kt"] == bad["wmax"] and e["kt"] > e["k"]]
    worst = max(top, key=lambda e: e["colsum"] * e["delta"])
    bad["entries"].remove(worst)
    bad["log10_B"] = certificate.bound_from_norms(bad["meta"], bad["entries"], bad["sources"], G, bad["wmax"])["log10_B"]
    return bad


def test_check_refuses_a_dropped_table(setup):
    """check_bound_record requires exactly the expected tables: deleting one and restating B is refused."""
    A, h, y, hp = setup
    lets = [(dict(t.co), 1) for t in h] + [(dict(t.co), 2) for t in y]
    rec = certificate.Engine(G, K, lets, WMAX).pairing_bound([(1, hp["l1"], 1)])
    zeta = lambda g, m, k: g >= 2 and m == g - 1 and k < WMAX
    certificate.check_bound_record(rec, G, zeta=zeta)
    bad = drop_largest_and_restate(rec)
    assert bad["log10_B"] <= rec["log10_B"]
    with pytest.raises(AssertionError):
        certificate.check_bound_record(bad, G, zeta=zeta)
    bad = copy.deepcopy(rec)
    bad["entries"] = [e for e in bad["entries"] if not e["zeta"]]
    bad["log10_B"] = certificate.bound_from_norms(bad["meta"], bad["entries"], bad["sources"], G, WMAX)["log10_B"]
    with pytest.raises(AssertionError):
        certificate.check_bound_record(bad, G, zeta=zeta)
