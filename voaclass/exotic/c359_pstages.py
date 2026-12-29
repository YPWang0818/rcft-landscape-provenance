"""
No. 359: the stages of the certificate on the blocks of V_{Gamma_P} (c359_p), modulo the prime ideal of the paper over p = 2097097.

    st_low_weights   step (1) at n <= nmax: dim ker T_n by blocks (the mapped sector kernels, checked against T on every block and
                     against dense elimination on the small ones) and the rank of the words in the exact base vectors of P (pulled
                     back from V_{E8+E8} into V_{Gamma_P} modulo p, the pull-back checked by transporting back)
    st_generators    g_n = dim P_n / D_n: complements S_n in every block below ntop, ranks of D_ntop in one block per W(A_3)-orbit
    st_condb         step (3): P_D = D_D + S_2(0) P_{D-1} (+ S_3(0) P_{D-2}) in the orbits where D_D is proper; T_3
    st_weight        steps (4), (5): rank D_n(w) against dim P_n(w) in the given (or all) orbits, with the generators up to gmax
    st_blocks        every block (n, w), n <= nmax: the images of the sector bases killed by T, independent, as many as
                     sum_m dim F_4[m] d(level); the dense nullity on the blocks of at most dense_max states (record 359/blocks.json)
Units (full mode): sector kernels (shared group p359_sector_kernels), the generators of each weight (group p359_gens_<ntop>), one
rank per orbit.  Ranks of blocks above the sketch width are ranks of sparse random projections: lower bounds (the safe direction).
"""
import time
from fractions import Fraction as F

import numpy as np

from . import modp, stage
from .c359_alg import FIELD, base_vectors, gram12, load
from .c359_p import PKernels, PSpace, Spans, op, orbit_fn, orbits, wkey, mulT
from .c359_sector import P0, Coset, ideal_000
from .coset import Transport

TABLE = [1, 16, 89, 640, 3549, 17342, 72999, 278560]


def _setup(lmax, dense_max=3000):
    S = PSpace(lmax)
    C = Coset(P0)
    K = PKernels(S, C, dense_max=dense_max)
    return S, K, Spans(S, K)


# ------------------------------------------------------------------------------------------------ the pull-back of the base vectors
def pull_back(S, vec, p=P0, r=None):
    """A KVec of V_{E8+E8} with momenta in Gamma_P (oscillators in the span of Gamma_P) as a vector of V_{Gamma_P} modulo the
    ideal: {block weight: (n, w, row)}; checked by transporting back."""
    import flint
    con = load()
    G12 = gram12(con)
    Bas, GP = con["Lambda_P_basis"], con["Lambda_P_gram"]
    tr = Transport(G12, Bas, GP)
    r = r or ideal_000(p)
    Bq = flint.fmpq_mat([[int(x) for x in row] for row in Bas])                       # 11 x 12
    Minv = Bq.transpose() * (Bq * Bq.transpose()).inv()                              # 12 x 11, Bas Minv = 1
    Mm = [[F(int(Minv[i, a].p), int(Minv[i, a].q)) for a in range(11)] for i in range(12)]
    Nq = Bq * Bq.transpose()
    dinv = pow(vec.den % p, -1, p)
    out = {}
    for (b16, osc), co in vec.co.items():
        assert not any(b16[12:]) and all(i < 12 for _, i in osc)
        b = flint.fmpq_mat(12, 1, [int(x) for x in b16[:12]])
        x = Nq.solve(Bq * b)
        xs = [F(int(x[i, 0].p), int(x[i, 0].q)) for i in range(11)]
        assert all(t.denominator == 1 for t in xs), "a momentum outside Gamma_P"
        xs = tuple(int(t) for t in xs)
        val = FIELD.reduce(tuple(F(c) for c in co), r, p) * dinv % p * tr.eta(xs) % p
        terms = {(): val}
        for (m, i) in osc:
            new = {}
            for o, c in terms.items():
                for a in range(11):
                    if Mm[i][a]:
                        k = tuple(sorted(o + ((m, a),), reverse=True))
                        new[k] = (new.get(k, 0) + c * (Mm[i][a].numerator * pow(Mm[i][a].denominator, -1, p))) % p
            terms = new
        for o, c in terms.items():
            if c:
                key = (xs, o)
                out[key] = (out.get(key, 0) + c) % p
    out = {k: v for k, v in out.items() if v}
    # transport back and compare
    back = {}
    for k, c in out.items():
        for k2, c2 in tr.image(k).items():
            kk = (tuple(k2[0]) + (0, 0, 0, 0), k2[1])
            back[kk] = (back.get(kk, 0) + c * c2) % p
    orig = {k: FIELD.reduce(tuple(F(c) for c in co), r, p) * dinv % p for k, co in vec.co.items()}
    ok = {k: v for k, v in back.items() if v} == {k: v for k, v in orig.items() if v}
    blocks = {}
    for k, c in out.items():
        n = int(F(np.array(k[0]) @ np.array(GP) @ np.array(k[0]), 2) + sum(m for m, _ in k[1]))
        w = S.weight_of(k)
        blocks.setdefault((n, w), {})[k] = c
    rows = {}
    for (n, w), d in blocks.items():
        idx = {k: i for i, k in enumerate(S.keys(n, w))}
        v = np.zeros(len(idx), dtype=np.int64)
        for k, c in d.items():
            v[idx[k]] = c
        rows[(n, w)] = v
    return rows, ok


def st_low_weights(params, log=print):
    t0 = time.time()
    nmax = params["nmax"]
    S, K, D = _setup(nmax)
    p = K.p
    base = base_vectors()
    letters, back_ok = [], True
    tops, tops1 = {}, {}
    for lab, wt, v in base:
        if wt > nmax:
            continue
        rows, ok = pull_back(S, v, p)
        back_ok &= ok
        assert len(rows) == 1, "a base vector is not homogeneous"
        (n, w), row = next(iter(rows.items()))
        letters.append(D.gen(n, w, row))
        (tops if n >= 2 else tops1).setdefault((n, w), []).append(row)
    dims, words, blocks, mism = [1], [1], 0, 0
    W = {(0, S.zero()): np.ones((1, 1), dtype=np.int64)}
    for n in range(1, nmax + 1):
        dn = 0
        ws = [w for w in S.weights(n) if S.size(n, w)]
        spans = {w: modp.Span(p, S.size(n, w)) for w in ws}
        for w in ws:
            chk = stage.unit(f"check_n{n}_{wkey(w)}", lambda n=n, w=w: K.check_block(n, w))
            blocks += 1
            mism += not (chk["killed_by_T"] and chk["independent"] and chk.get("dense", chk["mapped"]) == chk["mapped"])
            dn += chk["mapped"]
            for row in tops.get((n, w), []) + [r_ for (n1, w1), rs in tops1.items() if (n1, w1) == (n, w) for r_ in rs]:
                spans[w].append(row[None, :])
            # every mode t_(m) from the words of lower weight k into weight n: m = k + g - n - 1
            for g in letters:
                src = tuple(x - y for x, y in zip(w, g[1]))
                for k in range(0, n):
                    B = W.get((k, src))
                    m = k + g[0] - n - 1
                    if B is None or B.shape[0] == 0:
                        continue
                    M = op(S, g[2], g[3], m, g[0], g[1], k, src, p)
                    if M is not None:
                        spans[w].append(mulT(M, B, p))
        # closure under the weight-preserving modes t_(g-1) on the blocks that grew: of every letter up to weight
        # params["preserving_max"] (default 2), of the currents (the action of sl_4 + u(1)) above; any subset of the words is a lower bound
        cur_letters = [g for g in letters if g[0] == 1 or n <= params.get("preserving_max", 2)]
        todo = [w for w in ws if spans[w].rank()]
        done_rank = {}
        while todo:
            nxt = set()
            for w in todo:
                B = spans[w].basis.astype(np.int64)
                if done_rank.get(w) == B.shape[0]:
                    continue
                done_rank[w] = B.shape[0]
                for g in cur_letters:
                    tw = S.add(w, g[1])
                    if tw not in spans:
                        continue
                    M = op(S, g[2], g[3], g[0] - 1, g[0], g[1], n, w, p)
                    if M is None:
                        continue
                    r0 = spans[tw].rank()
                    spans[tw].append(mulT(M, B, p))
                    if spans[tw].rank() > r0:
                        nxt.add(tw)
            todo = sorted(nxt)
        wn = 0
        for w in ws:
            if spans[w].rank():
                W[(n, w)] = spans[w].basis.astype(np.int64)
            wn += spans[w].rank()
        dims.append(dn)
        words.append(wn)
        log(f"    weight {n}: dim ker T = {dn}, words {wn} [{time.time() - t0:.0f} s]")
    return {"source": "computed", "p": p, "nmax": nmax, "dims": dims, "words": words, "blocks_checked": blocks,
            "blocks_mismatched": mism, "pull_back_checked": bool(back_ok), "randomized_kernels": len(K.bounds),
            "total_failure_bound": sum(K.bounds.values()), "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------ generators
def generators_below(S, D, ntop, group, log=print):
    """S_1, ..., S_{ntop-1} (complements of D_n in every block), each weight one unit of the shared group."""
    gens = []
    counts, neutral = [], []
    z = S.zero()
    for n in range(1, ntop):
        def compute(n=n, gens=list(gens)):
            new = []
            for w in S.weights(n):
                if not S.size(n, w):
                    continue
                B = D.P_block(n, w)
                if B.shape[0] == 0:
                    continue
                rows = list(B) if n == 1 else D.complement(B, D.span(gens, n, w))
                new += [D.gen(n, w, row) for row in rows]
            return [[g[0], [str(x) for x in g[1]], [[list(k[0]), [list(o) for o in k[1]]] for k in g[2]], g[3]] for g in new]
        enc = stage.unit(f"S{n}", compute, group=group)
        new = [(g[0], tuple(F(x) for x in g[1]), [(tuple(k[0]), tuple(tuple(o) for o in k[1])) for k in g[2]],
                np.asarray(g[3], dtype=np.int64)) for g in enc]
        gens += new
        counts.append(len(new))
        neutral.append(sum(1 for g in new if g[1] == z))
        log(f"    weight {n}: {len(new)} strong generators ({neutral[-1]} of torus weight zero)")
    return gens, counts, neutral


def st_generators(params, log=print):
    t0 = time.time()
    ntop = params["ntop"]
    S, K, D = _setup(ntop)
    gens, counts, neutral = generators_below(S, D, ntop, stage.group_name("p359_gens", ntop), log)
    orbs = orbits(S, ntop)
    tot, ranks = 0, {}
    for w, size in sorted(orbs, key=lambda t: S.size(ntop, t[0])):
        r = stage.unit(f"rank{ntop}_{wkey(w)}", lambda w=w: int(D.span(gens, ntop, w, sketch=True).rank()))
        ranks[wkey(w)] = [r, size]
        tot += r * size
    return {"source": "computed", "p": K.p, "weight": ntop, "generators_below": counts, "neutral_below": neutral, "dim_C1": tot,
            "a_n": TABLE[ntop], "g_n": TABLE[ntop] - tot, "orbits": len(orbs), "randomized_kernels": len(K.bounds),
            "total_failure_bound": sum(K.bounds.values()), "seconds": round(time.time() - t0, 1)}


def st_condb(params, log=print):
    t0 = time.time()
    out = {}
    bounds = {}
    for Dw in params["weights"]:
        S, K, D = _setup(Dw + 1)
        gens, counts, neutral = generators_below(S, D, Dw + 1, stage.group_name("p359_gens", Dw + 1), log)
        low = [g for g in gens if g[0] < Dw]
        letters = [g for g in low if g[0] in (2, 3)]
        orbs = []
        for w, size in sorted(orbits(S, Dw), key=lambda t: S.size(Dw, t[0])):
            def one(w=w, size=size):
                B = D.P_block(Dw, w)
                dimP = int(B.shape[0])
                sp_ = D.span(low, Dw, w, sketch=True)
                r0 = int(sp_.rank())
                if r0 == dimP:
                    return None
                rk = {}
                for wt in (2, 3):
                    for t in letters:
                        if t[0] != wt:
                            continue
                        src = tuple(x - y for x, y in zip(w, t[1]))
                        sub = D.span([t], Dw, w, sketch=True, modes=[0])
                        if sub.rank():
                            sp_.append(sub.basis)
                    sp_.flush()
                    rk[wt] = int(sp_.rank())
                return {"block": [str(x) for x in w], "size": S.size(Dw, w), "orbit": size, "dim_P": dimP, "rank_C1": r0,
                        "rank_with_S2": rk[2], "rank_with_S2_S3": rk[3]}
            r = stage.unit(f"condb{Dw}_{wkey(w)}", one)
            if r is not None:
                orbs.append(r)
        out[str(Dw)] = {"p": K.p, "weight": Dw, "generators": sum(o["orbit"] * (o["dim_P"] - o["rank_C1"]) for o in orbs), "orbits": orbs}
        bounds.update(K.bounds)
        log(f"    condition (b) at weight {Dw}: {len(orbs)} orbits with generators [{time.time() - t0:.0f} s]")
    return {"source": "computed", "p": P0, "weights": out, "randomized_kernels": len(bounds), "total_failure_bound": sum(bounds.values()),
            "seconds": round(time.time() - t0, 1)}


def st_weight(params, log=print):
    """rank D_n(w) against dim P_n(w): params {"n", "gmax" (generators of weight <= gmax), "orbits": [weight strings] or None (all),
    "max_size": skip larger orbit blocks (smoke)}."""
    t0 = time.time()
    n, gmax = params["n"], params["gmax"]
    S, K, D = _setup(n)
    gens, counts, neutral = generators_below(S, D, gmax + 1, stage.group_name("p359_gens", gmax + 1), log)
    want = params.get("orbits")
    out = {}
    if want is None:
        todo = sorted(orbits(S, n), key=lambda t: S.size(n, t[0]))
    else:
        orbit = orbit_fn(S.G4)
        todo = [(tuple(F(x) for x in s.split(",")), None) for s in want]
        todo = [(w, len(orbit(w))) for w, _ in todo]
    todo = [(w, size) for w, size in todo if not (params.get("max_size") and S.size(n, w) > params["max_size"])]

    def one(item):
        w, size = item

        def compute():
            # dim P_n(w) from the dimensions of the sector kernels (the basis of P_n(w) is not built: 3624 vectors of 1.4 10^6
            # coordinates in the largest block of weight 7); the span is a subspace of P_n(w), so the generators stop at this rank
            dimP = K.dim(n, w)
            r = int(D.span(gens, n, w, sketch=True, target=dimP).rank())
            S.release()
            return {"orbit": size, "size": S.size(n, w), "dim_P": dimP, "rank_C1": r, "equal": r == dimP}
        return stage.unit(f"w{n}_{wkey(w)}", compute)
    out = {wkey(w): v for (w, _), v in zip(todo, stage.each(todo, one, log=log))}
    log(f"    weight {n}: {len(out)} orbits, {sum(1 for v in out.values() if v['equal'])} with rank = dim [{time.time() - t0:.0f} s]")
    bounds = K.all_bounds(n)
    return {"source": "computed", "p": K.p, "n": n, "gmax": gmax, "generators": counts, "orbits": out,
            "randomized_kernels": len(bounds), "per_kernel_bounds": bounds, "total_failure_bound": sum(bounds.values()),
            "seconds": round(time.time() - t0, 1)}


def bracket_orbits(S, t3_orbits, s5_orbits):
    """The W(A_3)-orbits of weight 7 that hold the brackets t_(0) s, t in T_3 (generators in the given orbits of weight 3), s in S_5:
    the torus weights w_t + w_s over all blocks of these orbits; representatives (smallest block) with orbit sizes."""
    orbit = orbit_fn(S.G4)
    tup = lambda w: tuple(F(x) for x in (w.split(",") if isinstance(w, str) else w))         # noqa: E731
    W3 = set().union(*[orbit(tup(w)) for w in t3_orbits])
    W5 = set().union(*[orbit(tup(w)) for w in s5_orbits])
    tw = {tuple(a + b for a, b in zip(x, y)) for x in W3 for y in W5}
    tw = {w for w in tw if S.size(7, w)}
    done, out = set(), []
    for w in sorted(tw):
        if w in done:
            continue
        o = orbit(w)
        done |= o
        out.append((min(o, key=lambda u: (S.size(7, u), u)), len(o)))
    return out, len(tw)


def st_weight7(params, log=print):
    """Step (5): the orbits of the brackets [T_3, S_5] (T_3: the generators of weight 3 in the orbits where S_2(0) P_2 + D_3 != P_3;
    S_5: the generators of weight 5, in the orbits where D_5 != P_5), then rank D_7(w) with the generators of weight <= gmax against
    dim P_7(w).  params: "t3_orbits", "s5_orbits" (from the stages condb and generators of the full run) or "orbits" directly."""
    if params.get("orbits") is None:
        S = PSpace(7)
        orbs, nblocks = bracket_orbits(S, params["t3_orbits"], params["s5_orbits"])
        params = dict(params, orbits=[wkey(w) for w, _ in orbs])
        log(f"    the brackets [T_3, S_5]: {nblocks} blocks in {len(orbs)} orbits")
    rec = st_weight(dict(params, n=7), log)
    rec["blocks"] = sum(v["orbit"] for v in rec["orbits"].values())
    return rec


# ------------------------------------------------------------------------------------------------ the blocks against the sector bases
BLOCK_TOTALS = [16, 89, 640, 3549, 17342]          # sum over the blocks of weight n = 1..5 of sum_m dim F_4[m] d(level): TABLE[1:6]
BLOCK_COUNTS = [73, 315, 769, 1355, 2189]          # the blocks (n, w) of V_{Gamma_P} with states, n = 1..5 (4701 in all)
DENSE_BLOCKS_FULL = 4331                           # of them, the blocks of at most 3000 states (n <= 5, every weight)


def st_blocks(params, log=print):
    """Stage blocks: for every block (n, w) of V_{Gamma_P} with states, 1 <= n <= nmax, the images of the sector bases under the
    tensor embedding (PKernels.basis: F_4[m] (x) e^gamma (x) the basis of ker T on the level of the sector, as step (2) computes it)

        are killed by T on the block, are linearly independent (rank modulo p), and their number is
        sum_m dim F_4[m] d(level) (PKernels.dim, d = the dimension of the sector kernel);

    on the blocks of at most dense_max states also the nullity of T by dense elimination modulo p.  One work unit per block.
    params: {"nmax", "dense_max"}.  Each entry of "blocks" is [states, mapped, expected, killed, independent, dense or None]."""
    import resource
    t0 = time.time()
    nmax, dense_max = params["nmax"], params.get("dense_max", 3000)
    S = PSpace(nmax)
    K = PKernels(S, Coset(P0), dense_max=dense_max)
    blocks, weights = {}, {}
    for n in range(1, nmax + 1):
        t1 = time.time()
        ws = [w for w in S.weights(n) if S.size(n, w)]
        rows = {}
        for w in ws:
            def compute(n=n, w=w):
                c = K.check_block(n, w)
                out = [S.size(n, w), c["mapped"], K.dim(n, w), c["killed_by_T"], c["independent"], c.get("dense")]
                S.release()
                return out
            rows[wkey(w)] = stage.unit(f"block_n{n}_{wkey(w)}", compute)
        blocks[str(n)] = rows
        v = list(rows.values())
        weights[str(n)] = {"blocks": len(v), "mapped": sum(x[1] for x in v), "expected": sum(x[2] for x in v),
                           "all_ok": all(_block_ok(x, dense_max) for x in v), "dense_compared": sum(x[5] is not None for x in v),
                           "largest_block": max(x[0] for x in v), "seconds": round(time.time() - t1, 1)}
        log(f"    weight {n}: {len(v)} blocks, {weights[str(n)]['mapped']} vectors, all ok: {weights[str(n)]['all_ok']} "
            f"[{time.time() - t0:.0f} s]")
    bounds = K.all_bounds(nmax)
    return {"source": "computed", "p": K.p, "nmax": nmax, "dense_max": dense_max, "weights": weights,
            "totals": [weights[str(n)]["mapped"] for n in range(1, nmax + 1)],
            "block_counts": [weights[str(n)]["blocks"] for n in range(1, nmax + 1)],
            "dense_compared": sum(w["dense_compared"] for w in weights.values()),
            "all_ok": all(w["all_ok"] for w in weights.values()), "blocks": blocks,
            "sector_kernels_randomized": len(bounds), "sector_kernels_failure_bound": sum(bounds.values()),
            "seconds": round(time.time() - t0, 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}


def _block_ok(x, dense_max):
    """One block: killed by T, independent, as many vectors as the sum over the sector levels, and (at most dense_max states, and
    only then) the dense nullity equal to that number."""
    states, mapped, expected, killed, indep, dense = x
    return (killed is True and indep is True and mapped == expected and (dense is not None) == (states <= dense_max)
            and (dense is None or dense == mapped))


def check_blocks(r, nmax=5):
    """The record of the stage blocks (nmax = 5 for the shipped record; a smoke run is checked with its own nmax): recounted from
    the entries of every block -- the block counts 73, 315, 769, 1355, 2189, the totals 16, 89, 640, 3549, 17342 (the table), every
    block killed by T, independent, with the expected number of vectors, the dense nullity on exactly the blocks of at most
    dense_max states (4331 for n <= 5) and equal there; the flags of the record agree with the recount."""
    assert r["nmax"] == nmax and r["p"] == P0 and r["dense_max"] == 3000
    bl = r["blocks"]
    assert sorted(bl, key=int) == [str(n) for n in range(1, nmax + 1)]
    counts = [len(bl[str(n)]) for n in range(1, nmax + 1)]
    totals = [sum(x[1] for x in bl[str(n)].values()) for n in range(1, nmax + 1)]
    expected = [sum(x[2] for x in bl[str(n)].values()) for n in range(1, nmax + 1)]
    assert counts == BLOCK_COUNTS[:nmax] == r["block_counts"], counts
    assert totals == expected == BLOCK_TOTALS[:nmax] == r["totals"], totals
    bad = [(n, k) for n, d in bl.items() for k, x in d.items() if not _block_ok(x, r["dense_max"])]
    assert not bad, f"blocks that fail: {bad[:5]}"
    dense = sum(x[5] is not None for d in bl.values() for x in d.values())
    assert dense == r["dense_compared"] and (nmax != 5 or dense == DENSE_BLOCKS_FULL), dense
    assert r["all_ok"] and all(r["weights"][n]["all_ok"] for n in bl)
    return True


def check_blocks_smoke(r):
    return check_blocks(r, nmax=r["nmax"])


def compare_blocks(s, f):
    """A smoke run (n <= 3) against the shipped record: the same blocks with the same entries in every weight it computed."""
    assert s["nmax"] <= f["nmax"] and s["dense_max"] == f["dense_max"] and s["p"] == f["p"]
    for n in range(1, s["nmax"] + 1):
        a, b = s["blocks"][str(n)], f["blocks"][str(n)]
        assert set(a) == set(b), f"weight {n}: other blocks"
        for k in a:
            assert list(a[k]) == list(b[k]), f"block ({n}, {k}): {a[k]} against {b[k]}"
    return True


def plan_blocks(params):
    S = PSpace(params["nmax"])
    units = [{"key": f"block_n{n}_{wkey(w)}", "size": S.size(n, w)} for n in range(1, params["nmax"] + 1)
             for w in S.weights(n) if S.size(n, w)]
    return {"units": units, "exponent": 1, "size_label": "states",
            "note": "one unit per block (n, w); the sector kernels are units of the group p359_sector_kernels, computed when a block "
                    "first needs them"}
