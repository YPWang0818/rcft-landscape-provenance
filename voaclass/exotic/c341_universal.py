"""
No. 341, Lemma ex341-B0: the Virasoro-universal part of the proof, exactly over Q from the Virasoro algebra alone (no model, no
lattice).  Light (well under a second).

In an algebra B satisfying Step 0 of the proof (B_n spanned by the Virasoro words on 1, W and, at weight 6, Q_p, with the form
non-degenerate on them), a product a_(n)b of a, b in {W, Q_p} of weight <= 6 is determined by its pairings with the words
L_{-mu} X (X in {1, W, Q_p}), and

    (L_{-mu} X, a_(n) b) = f(mu; h_a, n) (X, a_(n+|mu|) b),     f = prod_i ((mu_i + 1) h_a - mu_i - n_i - 1),  n_i = n + mu_1 + ... + mu_{i-1}

(L_k a_(n) b = ((k+1) h_a - k - n - 1) a_(n+k) b for a, b primary; L_{mu_1} acts first).  With the Gram matrix of the words (the
Shapovalov form at c = 17/10 times (X, X)) this gives every expansion used in the proof as (universal coefficients) x (one datum):

    Q_p = W_(1)W - D,   D = N sum ahat... (vacuum words) + (C/N) sum ahat... (W words)        [data N = (W,W), C = (W, W_(3)W)]
    W_(3)Q_p = xi Q_p + kappa sum beta_nu L_{-nu} W                                            [kappa = N6/N, N6 = (Q_p,Q_p)]
    Q_p(j)Q_p = delta_{j5} (x5/N6) Q_p + N6 sum vhat_j,mu L_{-mu} 1 + xi (N6/N) sum what_j,nu L_{-nu} W   (j = 5..8)

The coefficients computed here must equal data/exotic/341/uni.txt (computed in the model by normalising its expansions).  The
zero mode of a Virasoro word on a top vector v (L_k v = 0 for k >= 1, L_0 v = y v, a_(k) v = 0 for lowering modes) is

    o(L_{-n} a) v = (-1)^n (h_a + (n - 1) y) o(a) v      (any homogeneous a),

so the zero modes of the words on the vector v of the stage l1 are polynomials in y = 2/35 times 1 or w = o(W); with them the
invariants I_2, I_3, I_5 are recomputed from the recorded lattice-side numbers K, D_3, D_5, u, w, N, C and compared with (H2).
Also: the Gram determinants of the words used in Steps 0-2 (h = 0 with parts >= 2, levels <= 9; h = 4, levels <= 5; h = 6,
levels <= 3) are non-zero at c = 17/10 (the Kac determinant argument of Step 0).

    verify() -> record;  check(record) raises on a discrepancy
"""
import json
import os
from fractions import Fraction as F

from . import stage

C_B = F(17, 10)
Y_V = F(2, 35)
UNI_FILE = os.path.join(stage.ROOT, "data", "exotic", "341", "uni.txt")
L1_RECORD = os.path.join(stage.RECORDS, "341", "l1_invariants.json")
H2 = {"I1": F(49140100, 643977), "I2": F(1322519754920, 19510254459), "I3": F(2725375840, 29206251),
      "I5": F(-1583091405481040, 15042406187889)}


# ------------------------------------------------------------------------------------------------ Verma modules of Vir
def _partitions(n, mx=None, mn=1):
    """Partitions of n into parts in [mn, mx], weakly decreasing."""
    mx = n if mx is None else mx
    if n == 0:
        yield ()
        return
    for k in range(min(n, mx), mn - 1, -1):
        for rest in _partitions(n - k, k, mn):
            yield (k,) + rest


def _act(n, mono, c, h):
    """L_n applied to the PBW monomial L_{-mono[0]} ... L_{-mono[-1]} v (mono weakly decreasing) of M(c, h): dict mono -> coeff."""
    if not mono:
        if n > 0:
            return {}
        if n == 0:
            return {(): h}
        return {(-n,): F(1)}
    k, rest = mono[0], mono[1:]
    out = {}
    if n < 0 and -n >= k:                                   # already in order
        return {(-n,) + mono: F(1)}
    # L_n L_{-k} R = L_{-k} L_n R + (n + k) L_{n-k} R + delta_{n,k} c/12 (n^3 - n) R
    for m, cf in _act(n, rest, c, h).items():
        for m2, cf2 in _prepend(k, m, c, h).items():
            out[m2] = out.get(m2, 0) + cf * cf2
    if n + k:
        for m, cf in _act(n - k, rest, c, h).items():
            out[m] = out.get(m, 0) + (n + k) * cf
    if n == k:
        out[rest] = out.get(rest, 0) + c * (n ** 3 - n) / 12
    return {m: v for m, v in out.items() if v}


def _prepend(k, mono, c, h):
    """L_{-k} applied to a PBW monomial (k >= 1), re-ordered."""
    return _act(-k, mono, c, h)


def _vec_act(n, vec, c, h):
    out = {}
    for m, cf in vec.items():
        for m2, cf2 in _act(n, m, c, h).items():
            out[m2] = out.get(m2, 0) + cf * cf2
    return {m: v for m, v in out.items() if v}


def shapovalov(mu, nu, c, h):
    """<L_{-mu} v, L_{-nu} v> with <v, v> = 1 (L_{-mu} = L_{-mu_1} ... L_{-mu_r}; the adjoint applies L_{mu_1} first)."""
    vec = {tuple(nu): F(1)}
    for k in mu:
        vec = _vec_act(k, vec, c, h)
    return vec.get((), F(0))


def gram(words, c, h):
    return [[shapovalov(a, b, c, h) for b in words] for a in words]


def _det(M):
    M = [row[:] for row in M]
    n, d = len(M), F(1)
    for j in range(n):
        p = next((i for i in range(j, n) if M[i][j]), None)
        if p is None:
            return F(0)
        if p != j:
            M[j], M[p] = M[p], M[j]
            d = -d
        d *= M[j][j]
        for i in range(j + 1, n):
            if M[i][j]:
                r = M[i][j] / M[j][j]
                M[i] = [a - r * b for a, b in zip(M[i], M[j])]
    return d


def _solve(M, b):
    n = len(M)
    A = [row[:] + [b[i]] for i, row in enumerate(M)]
    for j in range(n):
        p = next(i for i in range(j, n) if A[i][j])
        A[j], A[p] = A[p], A[j]
        A[j] = [x / A[j][j] for x in A[j]]
        for i in range(n):
            if i != j and A[i][j]:
                A[i] = [x - A[i][j] * y for x, y in zip(A[i], A[j])]
    return [A[i][n] for i in range(n)]


# ------------------------------------------------------------------------------------------------ the universal coefficients
def f_factor(mu, ha, n):
    """(L_{-mu} X, a_(n) b) = f (X, a_(n + |mu|) b) for a, b primary, a of weight ha."""
    out, m = F(1), n
    for k in mu:
        out *= (k + 1) * ha - k - m - 1
        m += k
    return out


def _name(mu, base):
    return "".join(f"L{k}" for k in mu) + ("W" if base == "W" else "")


VAC_WORDS = {w: [mu for mu in _partitions(w, mn=2)] for w in range(0, 10)}
W_WORDS = {lev: list(_partitions(lev)) for lev in range(0, 6)}


def _expand(ha, n, weight, c=C_B):
    """Vacuum and W parts of a_(n) b (a of weight ha, the result of weight `weight`), per unit datum: vacuum coefficients
    (Sh_0^{-1} f, to be multiplied by (1, a_(n+weight... ) b)) and W coefficients (Sh_4^{-1} f, times (W, a_(n') b) / N)."""
    vw = VAC_WORDS[weight]
    vac = {}
    if vw:
        G = gram(vw, c, F(0))
        rhs = [f_factor(mu, ha, n) for mu in vw]
        vac = {_name(mu, "1"): x for mu, x in zip(vw, _solve(G, rhs))}
    wpart = {}
    if weight >= 4:
        ww = W_WORDS[weight - 4]
        G = gram(ww, c, F(4))
        rhs = [f_factor(mu, ha, n) for mu in ww]
        wpart = {_name(mu, "W"): x for mu, x in zip(ww, _solve(G, rhs))}
    return vac, wpart


def universal(c=C_B):
    """The coefficients of uni.txt, from the Virasoro algebra.  Words named as in the model: L4L2 = L_{-4}L_{-2}1, L1L1W =
    L_{-1}^2 W (L_{-n} 1 for a single part).  Q_p = W_(1)W - D, so ahat = -(the D coefficients per datum)."""
    v1, w1 = _expand(4, 1, 6, c)
    ahat = {k: -x for k, x in v1.items()}
    ahat.update({k: -x for k, x in w1.items()})
    _, w3 = _expand(4, 3, 6, c)
    vhat, what = {}, {}
    for j in (5, 6, 7, 8):
        v, w = _expand(6, j, 11 - j, c)
        vhat[str(j)] = v
        if w:
            what[str(j)] = w
    return {"ahat": ahat, "beta": w3, "vhat": vhat, "what": what}


def uni_lines(u):
    lines = [f"ahat_{k} {v}" for k, v in u["ahat"].items()] + [f"beta_{k} {v}" for k, v in u["beta"].items()]
    for j, d in u["vhat"].items():
        lines += [f"vhat_{j}_{k} {v}" for k, v in d.items()]
    for j, d in u["what"].items():
        lines += [f"what_{j}_{k} {v}" for k, v in d.items()]
    return lines


def shipped_uni():
    out = {}
    for line in open(UNI_FILE).read().split("\n"):
        if line.strip():
            k, v = line.split()
            out[k] = F(v)
    return out


# ------------------------------------------------------------------------------------------------ zero modes on a top
def _parse_word(name):
    """'L4L2' -> ([4, 2], '1'), 'L1L1W' -> ([1, 1], 'W'), 'W' -> ([], 'W')."""
    base = "W" if name.endswith("W") else "1"
    body = name[:-1] if base == "W" else name
    parts = [int(x) for x in body.split("L")[1:]] if body else []
    return parts, base


def zero_mode_factor(name, y):
    """o(word) v = factor * o(X) v on a top v of L_0-eigenvalue y (X = 1 or W); o(L_{-n} a) = (-1)^n (h_a + (n-1) y) o(a)."""
    parts, base = _parse_word(name)
    h = 0 if base == "1" else 4
    out = F(1)
    for n in reversed(parts):                                 # innermost letter first
        out *= (-1) ** n * (h + (n - 1) * y)
        h += n
    return out


def invariants_from_record(rec, uni, y=Y_V):
    """I_2, I_3, I_5 from the lattice-side numbers of the stage l1 (K, D3, D5, u, w, N4, C): K = -kappa w,
    D3 = -xi u - kappa sum beta o(word), D5 = -(x5/N6) u - N6 sum c_j vhat_j o(word) - xi (N6/N) sum c_j what_j o(word)."""
    v = {k: F(x) for k, x in rec["values"].items() if k not in ("c_A / 2", "c_B / 2")}
    N, C, w, u = v["N4"], v["C"], v["w"], v["u"]
    z = lambda name: zero_mode_factor(name, y) * (w if name.endswith("W") else 1)   # noqa: E731
    kappa = -v["K"] / w
    xi = -(v["D3"] + kappa * sum(b * z(k) for k, b in uni["beta"].items())) / u
    N6 = kappa * N
    cj = {"5": 1, "6": 3, "7": 3, "8": 1}
    vac = sum(cj[j] * cf * z(k) for j, d in uni["vhat"].items() for k, cf in d.items())
    wp = sum(cj[j] * cf * z(k) for j, d in uni["what"].items() for k, cf in d.items())
    qn = -(v["D5"] + N6 * vac + xi * N6 / N * wp) / u
    return {"kappa": kappa, "xi": xi, "I1": C ** 2 / N ** 3, "I2": kappa / N, "I3": xi * C / N ** 2, "I5": qn / N}


# ------------------------------------------------------------------------------------------------ the record
def verify(c=C_B):
    dets = {}
    for w in range(2, 10):
        dets[f"h=0,level={w}"] = _det(gram(VAC_WORDS[w], c, F(0)))
    for lev in range(1, 6):
        dets[f"h=4,level={lev}"] = _det(gram(W_WORDS[lev], c, F(4)))
    for lev in range(1, 4):
        dets[f"h=6,level={lev}"] = _det(gram(W_WORDS[lev], c, F(6)))
    u = universal(c)
    lines = uni_lines(u)
    shipped = shipped_uni()
    computed = dict(line.split() for line in lines)
    rec = json.load(open(L1_RECORD))
    inv = invariants_from_record(rec, u)
    z = {k: zero_mode_factor(k, Y_V) for k in ("L2", "L3", "L4", "L2L2", "L1W", "L2W", "L1L1W")}
    return {"c": str(c), "gram_determinants": {k: str(d) for k, d in dets.items()},
            "all_nonzero": all(d != 0 for d in dets.values()),
            "universal_lines": lines,
            "equal_to_uni_txt": set(shipped) == set(computed) and all(shipped[k] == F(computed[k]) for k in shipped),
            "beta": {k: str(x) for k, x in u["beta"].items()},
            "zero_mode_factors_y_2_35": {k: str(x) for k, x in z.items()},
            "invariants_from_l1_record": {k: str(x) for k, x in inv.items()},
            "equal_to_H2": all(inv[k] == H2[k] for k in H2)}


def check(r):
    assert r["all_nonzero"], "a Gram determinant of the words vanishes at c = 17/10"
    assert r["equal_to_uni_txt"], "the universal coefficients differ from data/exotic/341/uni.txt"
    assert r["beta"] == {"L2W": "100/257", "L1L1W": "-143/6168"}
    assert r["equal_to_H2"], r["invariants_from_l1_record"]
    return True


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = verify()
    check(r)
    print(json.dumps({k: v for k, v in r.items() if k != "universal_lines"}, indent=1))
    print(f"ok ({time.time() - t0:.2f} s)")
