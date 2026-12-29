"""
The coset C = Com_U(V_{Lambda_A}) = U cap V_{Lambda_C} of No. 163 inside the lattice vertex operator algebra V_K of the rank-3
lattice K = Lambda_C (Part III, Section "No. 163", Steps 2 and 4-6).

K has a basis k_a in Lambda (rows Kb, coordinates in the basis of Lambda), Gram matrix GK.  The embedding V_K -> V_Lambda is

    T(k_{a_1}(-n_1) ... k_{a_r}(-n_r) e^x) = eta(x) prod_s (sum_i Kb[a_s][i] alpha_i(-n_s)) e^{x Kb},

where eta: K -> {+-1} corrects the cocycle: both kernels use eps(u, v) = (-1)^{u^T E v}, E = 1 + strict upper triangle of the Gram
matrix (modulo 2) in their own bases (lvoa.c); D = Kb E_Lambda Kb^T - E_K is symmetric modulo 2 (checked) and
eta(x) = (-1)^q(x), q(x) = sum_{a<b} D_ab x_a x_b + sum_a D_aa x_a (x_a - 1)/2, so that eta(x + y) = eta(x) eta(y) (-1)^{x^T D y}.
T is a homomorphism of vertex algebras (checked on products of basis states, exactly).

    tr = Transport(G, Kb, GK);  tr.image(key) -> {key of V_Lambda: integer};  tr.vector(v) -> KVec of V_Lambda
    check_homomorphism(tr, A_K, A_L, trials)

Modulo a prime p (p0 = 2097143 in the paper): the raising words in the letters C[2] and X (the quasi-primary part of C[3]) span
W_n <= C^gen[n] (a lower bound for dim C[n]); C is orthogonal to the module N = C^gen . V_K[1] (the adjoint of a mode of C^gen maps C
into C[1] = 0 at weight one), so dim C[n] <= dim V_K[n] - rank N_n (an upper bound).  CosetEngine computes both, with the mode
tables of the letters cached per (letter weight, mode, source weight).
"""
import math
import time

import numpy as np

from . import chunked, modp, stage
from .exact import KVec
from .sector import Sector


def eps_matrix(G):
    r = len(G)
    return np.array([[1 if i == j else (int(G[i][j]) % 2 if i < j else 0) for j in range(r)] for i in range(r)], dtype=np.int64)


class Transport:
    def __init__(self, G, Kb, GK):
        self.G = [[int(x) for x in row] for row in G]
        self.Kb = np.array(Kb, dtype=np.int64)
        self.GK = [[int(x) for x in row] for row in GK]
        Gn = np.array(self.G, dtype=np.int64)
        if not np.array_equal(self.Kb @ Gn @ self.Kb.T, np.array(self.GK, dtype=np.int64)):
            raise ValueError("Kb does not have the Gram matrix GK")
        D = (self.Kb @ eps_matrix(self.G) @ self.Kb.T - eps_matrix(self.GK)) % 2
        if not np.array_equal(D, D.T):
            raise ArithmeticError("the two cocycles do not differ by a symmetric form")
        self.D = D
        self.d = len(self.GK)

    def eta(self, x):
        q = sum(int(self.D[a, b]) * x[a] * x[b] for a in range(self.d) for b in range(a + 1, self.d))
        q += sum(int(self.D[a, a]) * (x[a] * (x[a] - 1) // 2) for a in range(self.d))
        return -1 if q % 2 else 1

    def image(self, key):
        x, osc = key
        beta = tuple(int(v) for v in np.array(x, dtype=np.int64) @ self.Kb)
        acc = {(): self.eta(x)}
        for (m, a) in osc:
            new = {}
            for mono, c in acc.items():
                for i, co in enumerate(self.Kb[a]):
                    if co:
                        k2 = tuple(sorted(mono + ((m, i),), reverse=True))
                        new[k2] = new.get(k2, 0) + c * int(co)
            acc = new
        return {(beta, mono): c for mono, c in acc.items() if c}

    def vector(self, v):
        """T(v) for a KVec v of V_K."""
        out = {}
        z = (0,) * v.K.n
        for k, co in v.co.items():
            for k2, c in self.image(k).items():
                o = out.get(k2, z)
                out[k2] = tuple(a + c * b for a, b in zip(o, co))
        return KVec(v.K, out, v.den)


def check_homomorphism(tr, AK, AL, trials=200, seed=1):
    """T(a_(m) b) = T(a)_(m) T(b) on random pairs of basis states of V_K of weights 1, 2 (exact).  Returns (bad, nonzero, trials)."""
    import random
    rng = random.Random(seed)
    pool = [k for n in (1, 2) for k in AK.keys(n)]
    one = (1,) + (0,) * (AK.K.n - 1)
    bad = nonzero = 0
    for _ in range(trials):
        a, b = rng.choice(pool), rng.choice(pool)
        va, vb = KVec(AK.K, {a: one}), KVec(AK.K, {b: one})
        n = AK.vweight(va) + AK.vweight(vb)
        m = rng.randint(n - 1 - min(AK.lmax, AL.lmax), n - 1)
        lhs = tr.vector(AK.prod(va, m, vb))
        rhs = AL.prod(tr.vector(va), m, tr.vector(vb))
        bad += not (lhs - rhs).iszero()
        nonzero += not lhs.iszero()
    return bad, nonzero, trials


# ------------------------------------------------------------------------------------------------ modulo p
class CosetEngine:
    """Vertex subalgebras of V_K modulo p, with the mode tables of V_K computed once per (weight g of the acting vectors, mode m,
    source weight k) for all basis states of weight g and shared by every vector of that weight (letters, strong generators).

    letters: [(KVec, weight)] reduced at the ideal sqrt(D) -> r over p.  W[n]: a reduced echelon basis of the span of the raising
    words of weight n on the vacuum (rows over the basis of V_K[n])."""

    def __init__(self, GK, field, letters, p, r, nmax, log=None):
        self.GK = [[int(x) for x in row] for row in GK]
        self.p, self.r, self.nmax = int(p), r, nmax
        self.K = field
        self.S = Sector(self.GK, lmax=nmax, maxosc=max(12, nmax), modulus=self.p)
        self.log = log or (lambda m: None)
        self.letters = [(int(g), self.row(v, g)) for v, g in letters]
        self.W = {0: np.ones((1, 1), dtype=np.uint64)}
        self._tab = {}
        self.t_modes = 0.0
        self.units = {}                 # full mode: {"W" | "upper" | "strong" | "ring": stage.Units} (see checkpoint)

    def checkpoint(self, units, shared=(), tag=None):
        """Checkpoint the loops of this engine in full mode: `units` (the stage's stage.Units) for module_upper and ring, and for
        the parts in `shared` ("W": the spans W_n of raising; "strong") the directory coset_<part>_<tag> shared by the stages that
        build the same engine (tag: a hash of the lattice, prime, ideal, letters and nmax; computed from the rows when not
        given).  Pass-through units leave everything unchanged."""
        if tag is None:
            tag = stage.group_name("", self.GK, self.p, self.r, self.nmax, [g for g, _ in self.letters],
                                   *[x for _, x in self.letters])[1:]
        for part in ("W", "upper", "strong", "ring"):
            self.units[part] = units.sub(f"coset_{part}_{tag}") if part in shared else units
        return self

    def _u(self, part):
        return self.units.get(part) or stage.Units()

    def size(self, n):
        return self.S.size(n, ())

    def keys(self, n):
        return self.S.keys(n, ())

    def row(self, v, g):
        """A K-vector of V_K[g] as a row modulo the ideal."""
        idx = {k: i for i, k in enumerate(self.keys(g))}
        x = np.zeros(self.size(g), dtype=np.uint64)
        for k in v.co:
            x[idx[k]] = self.K.reduce(v.coeff(k), (self.r,), self.p)
        return x

    def table(self, g, m, k):
        """The triples of the modes m of all basis states of weight g on V_K[k] (sorted by row, col), cached."""
        key = (g, m, k)
        if key not in self._tab:
            t0 = time.time()
            self._tab[key] = self._build_table(g, m, k)
            self.t_modes += time.time() - t0
        return self._tab[key]

    def drop(self, g=None, m=None, k=None):
        """Forget the cached mode table (g, m, k); without arguments, all of them."""
        if g is None:
            self._tab.clear()
        else:
            self._tab.pop((g, m, k), None)

    def _build_table(self, g, m, k, chunks=32):
        """The table of `table` in compact form (rows, cols int32; values modulo p), built over chunks of the acting states so
        that the uncompressed triples of one chunk only are held at a time; sorted by (row, col) through one int64 key."""
        keys = self.keys(g)
        step = max(1, -(-len(keys) // chunks))
        R, C, A, V = [], [], [], []
        pp = np.int64(self.p)
        for a0 in range(0, len(keys), step):
            rows, cols, aidx, num, den = self.S.modes(keys[a0:a0 + step], m, g, (), k, ())
            if len(rows) == 0:
                continue
            R.append(rows.astype(np.int32))
            C.append(cols.astype(np.int32))
            A.append((aidx + a0).astype(np.int32) if len(keys) < 2 ** 31 else aidx.astype(np.int64) + a0)
            V.append((np.asarray(num, dtype=np.int64) % pp).astype(np.uint64))
            del rows, cols, aidx, num, den
        if not R:
            return None
        ncol = np.int64(max(1, self.size(k)))
        key = np.concatenate(R).astype(np.int64)              # one int64 key (row, col); rows and cols are read back from it
        del R
        key *= ncol
        key += np.concatenate(C)
        del C
        o = np.argsort(key)                                    # the order within one (row, col) is immaterial (sums modulo p)
        key = key[o]
        aidx = np.concatenate(A)[o].astype(np.int64)
        del A
        vals = np.concatenate(V)[o]
        del V, o
        rows = (key // ncol).astype(np.int32)
        cols = (key % ncol).astype(np.int32)
        del key
        return (rows, cols, aidx, vals)

    def _table_pieces(self, g, m, k, pieces):
        """The table of `table` as the tables of `pieces` groups of the acting states, one at a time and not cached: together
        the same triples (a table can have 10^9 of them, which do not fit in memory next to the bases)."""
        keys = self.keys(g)
        step = max(1, -(-len(keys) // pieces))
        ncol = np.int64(max(1, self.size(k)))
        pp = np.int64(self.p)
        for a0 in range(0, len(keys), step):
            t0 = time.time()
            rows, cols, aidx, num, den = self.S.modes(keys[a0:a0 + step], m, g, (), k, ())
            if len(rows):
                o = np.argsort(rows.astype(np.int64) * ncol + cols)
                tr = (rows[o].astype(np.int32), cols[o].astype(np.int32), aidx[o].astype(np.int64) + a0,
                      (np.asarray(num, dtype=np.int64)[o] % pp).astype(np.uint64))
                del rows, cols, aidx, num, den, o
            else:
                tr = None
            self.t_modes += time.time() - t0
            if tr is not None:
                yield tr

    def _act(self, X, g, m, k, src):
        """x_(m) s for the rows x of X (vectors of weight g) and the rows s of src (over V_K[k]): an (len(X) len(src)) x nt array,
        row l len(src) + i = x_l (m) s_i."""
        X = np.atleast_2d(X)
        nt = self.size(k + g - m - 1) if k + g - m - 1 >= 0 else 0
        tr = self.table(g, m, k) if nt else None
        if tr is None or src.shape[0] == 0:
            return np.zeros((0, nt), dtype=np.uint64)
        out = modp.apply_t(tr, X, np.ascontiguousarray(src.T), nt, self.p)
        L, _, kk = out.shape
        return np.ascontiguousarray(out.transpose(0, 2, 1)).reshape(L * kk, nt)

    def raising(self, nmax=None, targets=None, rows=None):
        """W_n for n <= nmax: the span of the raising words (t_(m) w, m <= g - 2) on the vacuum.

        targets: {n: T_n} with T_n an upper bound for dim C^gen[n] that is proved elsewhere (No. 163: the module bound of the
        coset dimensions).  The products are appended source weight by source weight from the top (k = n - 1 first), in blocks of
        source rows, and the span stops growing at rank T_n: it is then a subspace of C^gen[n] of dimension at least
        dim C^gen[n], i.e. C^gen[n] itself, whatever products were left out.  Without a target (or if it is not reached) every
        product is used, as before; the result is the same reduced echelon basis either way."""
        nmax = self.nmax if nmax is None else nmax
        targets = targets if targets is not None else getattr(self, "targets", None)
        self.raising_rows = getattr(self, "raising_rows", {})
        for n in range(1, nmax + 1):
            if n in self.W:
                continue
            T = (targets or {}).get(n)

            def one(n=n, T=T):                          # the work unit W<n> of the full run
                sp = modp.Span(self.p, self.size(n), cap=T)
                used, step = 0, rows or max(256, (T or 0) // 4)
                for k in range(n - 1, -1, -1):
                    for g, x in self.letters:
                        m = k + g - 1 - n
                        if m > g - 2 or self.W[k].shape[0] == 0:
                            continue
                        src = self.W[k]
                        for s in range(0, src.shape[0], step):
                            M = self.act(x, g, m, k, src[s:s + step])
                            used += M.shape[0]
                            sp.append(M)
                            if T is not None and sp.rank() >= T:
                                self.raising_rows[n] = used
                                return _by_pivot(sp.basis)
                self.raising_rows[n] = used
                return _by_pivot(sp.basis) if sp.rank() else np.zeros((0, self.size(n)), dtype=np.uint64)
            self.W[n] = self.echelon(self._u("W")(f"W{n}", one))
            self.log(f"   W_{n}: rank {self.W[n].shape[0]} of {self.size(n)}")
        return {n: int(self.W[n].shape[0]) for n in sorted(self.W)}

    def module_upper(self, nmax=None):
        """dim V_K[n] - rank N_n, N_n >= the span of the words of raising and weight-preserving modes of the letters on V_K[1] (all
        of weight one): vectors of the module C^gen . V_K[1], which is orthogonal to C; an upper bound for dim C[n]."""
        nmax = self.nmax if nmax is None else nmax
        N = {1: np.eye(self.size(1), dtype=np.uint64)}
        out = {}
        for n in range(2, nmax + 1):
            def one(n=n):                               # the work unit N<n>: N_n (kept when a later weight needs it) and the bound
                sp = modp.Span(self.p, self.size(n))
                for g, x in self.letters:
                    for k in range(n - 1, 0, -1):
                        m = k + g - 1 - n
                        if m > g - 1 or N[k].shape[0] == 0:
                            continue
                        sp.append(self.act(x, g, m, k, N[k]))
                Nn = sp.basis if sp.rank() else np.zeros((0, self.size(n)), dtype=np.uint64)
                return {"N": Nn if n < nmax else None, "bound": int(self.size(n) - Nn.shape[0])}
            r = self._u("upper")(f"N{n}", one)
            N[n] = r["N"]
            out[n] = r["bound"]
            self.log(f"   N_{n}: rank {self.size(n) - out[n]}, upper bound {out[n]}")
        return out

    # -------------------------------------------------------------------------------------------- the module bound in bounded memory
    def omega_row(self):
        """omega_K = (1/2) sum G^-1_ij k_i(-1) k_j(-1) as a row over V_K[2], modulo p."""
        import flint
        Gi = flint.fmpq_mat(len(self.GK), len(self.GK), [int(x) for row in self.GK for x in row]).inv()
        idx = {k: i for i, k in enumerate(self.keys(2))}
        om = np.zeros(self.size(2), dtype=np.uint64)
        z = (0,) * len(self.GK)
        for i in range(len(self.GK)):
            for j in range(len(self.GK)):
                q = Gi[i, j] / 2
                if q != 0:
                    key = (z, tuple(sorted(((1, i), (1, j)), reverse=True)))
                    om[idx[key]] = (int(om[idx[key]]) + int(q.p) % self.p * pow(int(q.q), -1, self.p)) % self.p
        return om

    def _letter_pieces(self, x, g, piece):
        """The support of the row x (over the keys of weight g) in groups of at most `piece` keys: [(key indices, coefficients)]."""
        sup = [int(i) for i in np.nonzero(x)[0]]
        return [(sup[a:a + piece], np.ascontiguousarray(x[sup[a:a + piece]][None, :], dtype=np.uint64))
                for a in range(0, len(sup), piece)]

    def _piece_table(self, g, m, k, idx):
        keys = self.keys(g)
        rows, cols, aidx, num, den = self.S.modes([keys[i] for i in idx], m, g, (), k, ())
        if len(rows) == 0:
            return None
        o = np.lexsort((cols, rows))
        return (rows[o].astype(np.int32), cols[o].astype(np.int32), aidx[o],
                np.asarray(num, dtype=np.int64)[o].astype(np.uint64) % np.uint64(self.p))

    def module_upper_qp(self, nmax=None, targets=None, extra=64, chunk=256, piece=4, budget=5e8, seed=11, store=None):
        """The same bound as module_upper, dim C[n] <= dim V_K[n] - dim N_n for the module N = C^gen . V_K[1] (C is orthogonal to N),
        with the rank of N_n bounded below in bounded memory:

          N is stable under L_-1 and L_1 (omega_K in C^gen) and L_-1 is injective in positive weights, so
              dim N_n = sum_{m <= n} dim QP(N)_m,      QP(N)_m = N_m cap ker L_1;
          QP(N)_m contains P_m t_(g-1-j) q for the letters t (weight g), j >= 1 and q in QP(N)_{m-j}, P_m = sum_k a_k L_-1^k L_1^k
          the projector of V_K[m] onto ker L_1 along L_-1 V_K[m-1];
          the rank of these vectors is bounded below by the rank of their images under a sparse random map to `targets[m] + extra`
          coordinates (a sketch: ranks can only drop), accumulated in an echelon basis of 32-bit entries in batches.

        QP(N)_1 = V_K[1].  The quasi-primary vectors that raise the rank are written to disk (`store`, else the unit directory in
        full mode, else a temporary directory) as 32-bit rows and streamed back in chunks as the sources of the higher weights.
        The mode tables of a letter are computed for groups of `piece` keys of its support; the groups of one (letter, mode,
        source weight) are kept while they fit in `budget` bytes, the others are recomputed for every chunk of sources (memory
        against time).  targets ({m: the expected dim QP(N)_m}) only stop a weight early.  Full mode (checkpoint): one unit QP<n>
        per weight.  Memory at weight n: the sketched echelon (rank x columns x 4 bytes), the kept tables (<= budget), one chunk of
        sources with its images and their L_1-descendants."""
        import os
        import resource
        import tempfile
        nmax = self.nmax if nmax is None else nmax
        U = self._u("upper")
        tmp = None
        if store is None:
            store = U.dir if U.active else None
        if store is None:
            tmp = tempfile.mkdtemp(prefix="qpstore_")
            store = tmp
        os.makedirs(store, exist_ok=True)
        p = self.p
        pp = np.uint64(p)
        om = self.omega_row()
        om_pieces = self._letter_pieces(om, 2, len(self.keys(2)))
        om_tab = {}
        sizes = [self.size(n) for n in range(nmax + 1)]                 # the sketch of weight n is seeded by (seed, n)

        def path(n):
            return os.path.join(store, f"QP{n}.u32")

        def sources(n):
            if n == 1:
                yield np.eye(sizes[1], dtype=np.uint64)
                return
            nb = os.path.getsize(path(n))
            if nb == 0:
                return
            mm = np.memmap(path(n), dtype=np.uint32, mode="r").reshape(-1, sizes[n])
            for a in range(0, mm.shape[0], chunk):
                yield np.asarray(mm[a:a + chunk], dtype=np.uint64)

        def omega_mode(m, w, V):
            """omega_(m) on rows V over V_K[w] (L_1: m = 2, L_-1: m = 0), with the tables of the support of omega cached."""
            nt = w + 1 - m
            out = np.zeros((V.shape[0], sizes[nt] if nt <= nmax else self.size(nt)), dtype=np.uint64)
            for idx, X in om_pieces:
                key = (m, w)
                if key not in om_tab:
                    om_tab[key] = self._piece_table(2, m, w, idx)
                tr = om_tab[key]
                if tr is None:
                    continue
                img = modp.apply_t(tr, X, np.ascontiguousarray(V.T), out.shape[1], p)
                out = (out + img[0].T) % pp
            return out

        def projector(n, V):
            a = _projector_coefficients(n, p)
            down = [V]
            cur = V
            for k in range(1, n):
                cur = omega_mode(2, n - k + 1, cur)
                if not cur.any():
                    break
                down.append(cur)
            out = np.zeros_like(V)
            for k, D in enumerate(down):
                if a[k] == 0 or not D.any():
                    continue
                up = D
                for t in range(k):
                    up = omega_mode(0, n - k + t, up)
                out = (out + np.uint64(a[k]) * up) % pp
            return out
        cum, out, rec = 0, {}, {}
        for n in range(1, nmax + 1):
            key = f"QP{n}"
            if U.done(key):
                st = U.load(key)
                cum, out[n], rec[n] = st["cum"], st["bound"], st["rec"]
                continue
            t0 = time.time()
            if n == 1:
                rank = sizes[1]
                np.eye(sizes[1], dtype=np.uint32).tofile(path(1))
                r1 = {"rank_QP": rank, "columns": sizes[1], "candidates": sizes[1]}
            else:
                target = None if targets is None else targets.get(n)
                d = sizes[n] if target is None or target + extra >= sizes[n] else target + extra
                maxrank = min(d, sizes[n] - sizes[n - 1], target if target is not None else d)
                Sk = _sketch(sizes[n], d, p, np.random.default_rng([seed, n])) if d < sizes[n] else None
                ech = _Echelon32(p, d, maxrank)
                fout = open(path(n) + ".tmp", "wb")
                cand, done, recomputed = 0, False, 0
                for k in range(n - 1, 0, -1):
                    for g, x in self.letters:
                        m = g - 1 - (n - k)
                        pieces = self._letter_pieces(x, g, piece)
                        kept_tabs, used = {}, 0
                        for Q in sources(k):
                            V = np.zeros((Q.shape[0], sizes[n]), dtype=np.uint64)
                            for t, (idx, X) in enumerate(pieces):
                                tr = kept_tabs.get(t)
                                if tr is None:
                                    tr = self._piece_table(g, m, k, idx)
                                    if tr is None:
                                        kept_tabs[t] = False
                                        continue
                                    nb = sum(a_.nbytes for a_ in tr)
                                    if used + nb <= budget:
                                        kept_tabs[t] = tr
                                        used += nb
                                    else:
                                        recomputed += 1
                                elif tr is False:
                                    continue
                                img = modp.apply_t(tr, X, np.ascontiguousarray(Q.T), sizes[n], p)
                                V = (V + img[0].T) % pp
                                del img
                            if not V.any():
                                continue
                            V = projector(n, V)
                            V = V[np.any(V != 0, axis=1)]
                            if V.shape[0] == 0:
                                continue
                            cand += V.shape[0]
                            Z = _apply_sketch(Sk, V, p) if Sk is not None else V
                            new = ech.append(Z)
                            if new and n < nmax:              # the last weight's rows are no one's sources
                                np.ascontiguousarray(V[new], dtype=np.uint32).tofile(fout)
                            if ech.r >= maxrank or (target is not None and ech.r >= target):
                                done = True
                                break
                        del kept_tabs
                        if done:
                            break
                    if done:
                        break
                fout.flush()
                os.fsync(fout.fileno())
                fout.close()
                os.replace(path(n) + ".tmp", path(n))
                rank = ech.r
                r1 = {"rank_QP": rank, "columns": d, "candidates": cand, "echelon_bytes": int(ech.B.nbytes),
                      "tables_recomputed": recomputed}
                del ech
            cum += rank
            out[n] = int(sizes[n] - cum)
            r1.update({"dim_V": sizes[n], "cumulative": cum, "bound": out[n], "seconds": round(time.time() - t0, 1),
                       "max_rss_MB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)})
            rec[n] = r1
            self.log(f"   peak memory so far {r1['max_rss_MB']} MB")
            U.save(key, {"cum": cum, "bound": out[n], "rec": r1}, time.time() - t0)
            self.log(f"   QP(N)_{n}: rank {rank}, dim N_{n} >= {cum}, upper bound {out[n]} [{time.time() - t0:.0f} s]")
        if tmp:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        self.qp_record = rec
        return {n: out[n] for n in range(2, nmax + 1)}

    def raising_bounded(self, nmax=None, targets=None, extra=64, chunk=256, piece=4, budget=5e8, seed=13, store=None):
        """rank W_n (the raising words on the vacuum, a lower bound for dim C^gen[n]) in bounded memory: the rank of the words is
        bounded below by the rank of their images under a sparse random map to `targets[n] + extra` coordinates (ranks can only
        drop), in a 32-bit echelon; the words that raise it are written to disk and are the sources of the higher weights (a
        subspace of W_k when the sketch loses rank: the bound stays valid).  Same tables in pieces as module_upper_qp.  Full mode:
        one unit RW<n> per weight.  Returns {n: rank}."""
        import os
        import resource
        import tempfile
        nmax = self.nmax if nmax is None else nmax
        U = self._u("upper")
        tmp = None
        if store is None:
            store = U.dir if U.active else None
        if store is None:
            tmp = tempfile.mkdtemp(prefix="rwstore_")
            store = tmp
        os.makedirs(store, exist_ok=True)
        p, pp = self.p, np.uint64(self.p)
        sizes = [self.size(n) for n in range(nmax + 1)]

        def path(n):
            return os.path.join(store, f"RW{n}.u32")

        def sources(n):
            if n == 0:
                yield np.ones((1, 1), dtype=np.uint64)
                return
            if os.path.getsize(path(n)) == 0:
                return
            mm = np.memmap(path(n), dtype=np.uint32, mode="r").reshape(-1, sizes[n])
            for a in range(0, mm.shape[0], chunk):
                yield np.asarray(mm[a:a + chunk], dtype=np.uint64)
        out, rec = {0: 1}, {}
        for n in range(1, nmax + 1):
            key = f"RW{n}"
            if U.done(key):
                st = U.load(key)
                out[n], rec[n] = st["rank"], st["rec"]
                continue
            t0 = time.time()
            target = None if targets is None else targets.get(n)
            d = sizes[n] if target is None or target + extra >= sizes[n] else target + extra
            maxrank = min(d, target) if target is not None else d
            Sk = _sketch(sizes[n], d, p, np.random.default_rng([seed, n])) if d < sizes[n] else None
            ech = _Echelon32(p, d, maxrank)
            fout = open(path(n) + ".tmp", "wb")
            done, recomputed = False, 0
            for k in range(n - 1, -1, -1):
                for g, x in self.letters:
                    m = k + g - 1 - n
                    if m > g - 2:
                        continue
                    pieces = self._letter_pieces(x, g, piece)
                    kept_tabs, used = {}, 0
                    for Q in sources(k):
                        V = np.zeros((Q.shape[0], sizes[n]), dtype=np.uint64)
                        for t, (idx, X) in enumerate(pieces):
                            tr = kept_tabs.get(t)
                            if tr is None:
                                tr = self._piece_table(g, m, k, idx)
                                if tr is None:
                                    kept_tabs[t] = False
                                    continue
                                nb = sum(a_.nbytes for a_ in tr)
                                if used + nb <= budget:
                                    kept_tabs[t] = tr
                                    used += nb
                                else:
                                    recomputed += 1
                            elif tr is False:
                                continue
                            img = modp.apply_t(tr, X, np.ascontiguousarray(Q.T), sizes[n], p)
                            V = (V + img[0].T) % pp
                        V = V[np.any(V != 0, axis=1)]
                        if V.shape[0] == 0:
                            continue
                        Z = _apply_sketch(Sk, V, p) if Sk is not None else V
                        new = ech.append(Z)
                        if new and n < nmax:
                            np.ascontiguousarray(V[new], dtype=np.uint32).tofile(fout)
                        if ech.r >= maxrank or (target is not None and ech.r >= target):
                            done = True
                            break
                    del kept_tabs
                    if done:
                        break
                if done:
                    break
            fout.flush()
            os.fsync(fout.fileno())
            fout.close()
            os.replace(path(n) + ".tmp", path(n))
            out[n] = ech.r
            rec[n] = {"rank": ech.r, "columns": d, "echelon_bytes": int(ech.B.nbytes), "tables_recomputed": recomputed,
                      "seconds": round(time.time() - t0, 1),
                      "max_rss_MB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
            del ech
            U.save(key, {"rank": out[n], "rec": rec[n]}, time.time() - t0)
            self.log(f"   W_{n}: rank >= {out[n]} [{time.time() - t0:.0f} s]")
        if tmp:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        self.rw_record = rec
        return out

    def quasi_primary(self, vectors, g):
        """The rows of the span of `vectors` (rows over V_K[g]) killed by L_1 = omega_(2), omega_K = the conformal vector of V_K."""
        import flint
        Gi = flint.fmpq_mat(len(self.GK), len(self.GK), [int(x) for row in self.GK for x in row]).inv()
        idx = {k: i for i, k in enumerate(self.keys(2))}
        om = np.zeros(self.size(2), dtype=np.uint64)
        z = (0,) * len(self.GK)
        for i in range(len(self.GK)):
            for j in range(len(self.GK)):
                q = Gi[i, j] / 2
                if q != 0:
                    key = (z, tuple(sorted(((1, i), (1, j)), reverse=True)))
                    om[idx[key]] = (int(om[idx[key]]) + int(q.p) % self.p * pow(int(q.q), -1, self.p)) % self.p
        img = self.act(om, 2, 2, g, vectors)                                # rows L_1 v
        # the left kernel of img: combinations c with c img = 0
        sp = modp.Span(self.p, img.shape[0], base=img.T.copy())
        ker = sp.kernel().T                                                   # rows c
        if ker.shape[0] == 0:
            return np.zeros((0, vectors.shape[1]), dtype=np.uint64), om
        out = modp.rref(_mulmod(ker, vectors, self.p), self.p)[0]
        return out, om

    def strong(self, letters, wmax, letters_upto=5):
        """The strong generators of the subalgebra generated by `letters` ([(weight, row)]: a basis of C[2] and the quasi-primary
        part of C[3]) in the form of the lemma "recursive strong generation with letters of higher weight":

            N_n(S) = sum over s in S, k >= 1 of s_(-k) N_{n - wt s - k + 1}(S),
            S_d (4 <= d <= letters_upto) = rows of the echelon basis of W_d completing the decomposable part (letters T as well),
            S_d (d > letters_upto) = vectors t_(0) s (t in T, s in S_{d + 1 - wt t}) completing it;

        per weight n <= wmax: rank W_n, the rank of the decomposable part, the generators, rank N_n(S), N_n(S) in W_n.  Full mode
        (checkpoint): one work unit per weight (its record, N_n(S), the generators chosen)."""
        self.raising(wmax)
        U = self._u("strong")
        T = list(letters)
        S = {}
        for g, x in letters:
            S.setdefault(g, []).append(x)
        N = {0: np.ones((1, 1), dtype=np.uint64), 1: np.zeros((0, self.size(1)), dtype=np.uint64)}
        rec = {}
        for n in range(2, wmax + 1):
            key = f"S{n}_u{letters_upto}"
            if U.done(key):
                try:
                    st = U.load(key)
                    if st["assigned"]:
                        S[n] = st["chosen"]
                    T = T + [(n, x) for x in st["T_added"]]
                    N[n], rec[n] = st["N"], st["rec"]
                    continue
                except Exception:                     # an unreadable checkpoint: recompute this weight
                    pass
            t0 = time.time()
            assigned, added = False, []
            dec = modp.Span(self.p, self.size(n))
            for d in sorted(S):
                if d >= n:
                    continue
                X = np.array(S[d], dtype=np.uint64)
                for k in range(1, n - d + 2):
                    src = n - d - k + 1
                    if src < 0 or N[src].shape[0] == 0:
                        continue
                    dec.append(self.act(X, d, -k, src, N[src]))
            rdec = dec.rank()
            rankW = int(self.W[n].shape[0])
            chosen, kinds = [], []
            if n in (2, 3):
                if S.get(n):
                    dec.append(np.array(S[n], dtype=np.uint64))
            elif n <= letters_upto and rdec < rankW:
                for wi in range(self.W[n].shape[0]):
                    before = dec.rank()
                    dec.append(self.W[n][wi:wi + 1])
                    if dec.rank() > before:
                        chosen.append(self.W[n][wi].copy())
                        kinds.append("row of W")
                S[n] = chosen
                T = T + [(n, x) for x in chosen]
                assigned, added = True, list(chosen)
            elif rdec < rankW:
                for g, tx in T:
                    for sx in S.get(n + 1 - g, []):
                        v = self.act(tx, g, 0, n + 1 - g, np.atleast_2d(sx))
                        if v.shape[0] == 0 or not v.any():
                            continue
                        before = dec.rank()
                        dec.append(v)
                        if dec.rank() > before:
                            chosen.append(v[0].copy())
                            kinds.append("t_(0) s")
                        if dec.rank() >= rankW:
                            break
                    if dec.rank() >= rankW:
                        break
                S[n] = chosen
                assigned = True
            dec.flush()
            N[n] = dec.basis if dec.rank() else np.zeros((0, self.size(n)), dtype=np.uint64)
            rN = int(N[n].shape[0])
            inW = rN == 0 or modp.Span(self.p, self.size(n), base=self.W[n]).contains(N[n])
            rec[n] = {"rank_W": rankW, "rank_decomposable": int(rdec), "generators": len(S.get(n, [])) if n > 3 else len(S.get(n, [])),
                      "rank_N": rN, "N_in_W": bool(inW), "equal": rN == rankW, "generator_kinds": sorted(set(kinds))}
            self.log(f"   weight {n}: rank W {rankW}, decomposable {rdec}, generators {rec[n]['generators']}, rank N {rN} "
                     f"[{time.time() - t0:.0f} s]")
            U.save(key, {"rec": rec[n], "N": N[n], "assigned": assigned, "chosen": S[n] if assigned else [], "T_added": added},
                   time.time() - t0)
        self.generators = {d: np.array(v, dtype=np.uint64).reshape(len(v), self.size(d)) for d, v in S.items() if len(v)}
        return {"weights": rec, "letter_weights": [g for g, _ in T],
                "generators_by_weight": {str(n): len(v) for n, v in sorted(S.items())}}


    # -------------------------------------------------------------------------------------------- the C_2-algebra
    def echelon(self, B):
        """B as a reduced echelon basis in pivot order (B itself when it is one already: no copy).  Every W[n] is kept in this
        form, since coords(n, .) reads coordinates at the pivots and the vectors are rebuilt as coordinates times W[n] (W_n
        stored by an earlier version of raising need not be reduced: Nos. 163 W_10, W_11, which made x_(-1) C_2(C)_10 wrong)."""
        if B.shape[0] == 0 or _echelon_pivots(B) is not None:
            return B
        R = _by_pivot(modp.rref(B, self.p)[0])
        if R.shape[0] != B.shape[0] or _echelon_pivots(R) is None:
            raise ArithmeticError("the rows of W are not independent")
        return R

    def coords(self, n, V):
        """Coordinates in the echelon basis W[n] of rows V that lie in its span (the entries at the pivot columns)."""
        if not hasattr(self, "_piv"):
            self._piv = {}
        if n not in self._piv:
            self.W[n] = self.echelon(self.W[n])        # coordinates are entries at the pivots: W[n] must be reduced
            self._piv[n] = _echelon_pivots(self.W[n]) if self.W[n].shape[0] else np.zeros(0, np.int64)
        return np.ascontiguousarray(V[:, self._piv[n]])

    def ring(self, gens, nmax, qmax=None, log=None):
        """R = C / C_2(C) for C = the subalgebra with the strong generators gens ({weight: rows}), modulo p, weights <= nmax:

            C_2(C)_n >= sum_x x_(-1) C_2(C)_{n - g} + sum_x sum_{j >= 2} x_(-j) C_{n - g - j + 1}   (Li; x strong generators)
            dim R_n <= rank W_n - rank of that span;
            the normally ordered monomials x_{i1}(-1) ... x_{ik}(-1) 1 (i1 <= ... <= ik) span R; those of length >= 2 the products
            of lower generators; the relations of R in degree n = the kernel of the monomials -> R_n, minimal ones modulo the
            ideal generated by the lower relations; Q_n (n <= qmax) = dim of the degree-n part of the polynomial ring on the
            generators modulo the relations found (an upper bound for dim R_n: R is a quotient of it).  Full mode (checkpoint): one
        work unit per weight n <= nmax (R<n>: C_2(C)_n, the monomials, the relations, the record) and per degree of Q (Q<n>)."""
        log = log or (lambda m: None)
        U = self._u("ring")
        p = self.p
        self.raising(nmax)
        glist = [(g, x) for g in sorted(gens) for x in gens[g]]
        wts = [g for g, _ in glist]
        dims = {n: int(self.W[n].shape[0]) for n in range(nmax + 1)}
        gmin = min(wts) if wts else nmax + 1
        for n in range(max(1, nmax - gmin + 1), nmax + 1):   # never a source below nmax + 1: only the pivots are read (memory:
            self.coords(n, np.zeros((0, self.size(n)), dtype=np.uint64))   # W_14 of No. 163 is 13 GB); raising reloads them
            del self.W[n]
        C2 = {n: np.zeros((0, dims[n]), dtype=np.uint64) for n in range(nmax + 1)}
        mono = {0: [((), np.ones((1,), dtype=np.uint64))]}       # weight -> [(word, coordinates in C_n)]
        rec = {"dim_C": {}, "C2_lower": {}, "R_upper": {}, "products_span": {}, "new_generators": {}, "relations": {},
               "minimal_relations": {}}
        rels = {}                                                 # weight -> rows over the monomials of that weight
        mono_index = {0: {(): 0}}
        t0 = time.time()
        for n in range(2, nmax + 1):
            if U.done(f"R{n}"):
                try:
                    st = U.load(f"R{n}")
                    C2[n], rels[n] = st["C2"], st["rels"]
                    mono[n] = list(zip(st["words"], list(st["vecs"])))
                    mono_index[n] = {w: t for t, (w, _) in enumerate(mono[n])}
                    for k, v in st["rec"].items():
                        rec[k][str(n)] = v
                    continue
                except Exception:                     # an unreadable checkpoint: recompute this weight
                    pass
            t1 = time.time()
            sp = modp.Span(p, dims[n])
            mono[n] = []                                  # the monomials of weight n, in the order (generator, word)
            for g in sorted(set(wts)):                    # glist is sorted by weight: one pass per weight, each table once
                members = [(i, x) for i, (gg, x) in enumerate(glist) if gg == g]
                if n - g >= 0:
                    if C2[n - g].shape[0]:
                        src = _mulmod(C2[n - g], self.W[n - g], p)
                        for i, x in members:
                            sp.append(self.act_coords(n, x, g, -1, n - g, src))
                        del src
                    for i, x in members:
                        words = [(word, cv) for word, cv in mono.get(n - g, []) if not (word and word[0] < i)]
                        if words:
                            src = _mulmod(np.array([cv for _, cv in words], dtype=np.uint64), self.W[n - g], p)
                            vs = self.act_coords(n, x, g, -1, n - g, src)
                            mono[n].extend(((i,) + word, vs[t]) for t, (word, _) in enumerate(words))
                    self.drop(g, -1, n - g)
                for j in range(2, n - g + 2):
                    k = n - g - j + 1
                    if k >= 0 and dims[k]:
                        for i, x in members:
                            sp.append(self.act_coords(n, x, g, -j, k, self.W[k]))
                        self.drop(g, -j, k)
            C2[n] = sp.basis if sp.rank() else np.zeros((0, dims[n]), dtype=np.uint64)
            del sp
            self.S.release()
            mono_index[n] = {w: t for t, (w, _) in enumerate(mono[n])}
            M = np.array([v for _, v in mono[n]], dtype=np.uint64).reshape(len(mono[n]), dims[n])
            red = modp.reduce(M, *modp.echelon(C2[n], p), p) if C2[n].shape[0] else M
            rk_all = modp.rank(red, p) if red.shape[0] else 0
            prod = red[[t for t, (w, _) in enumerate(mono[n]) if len(w) >= 2]]
            rk_prod = modp.rank(prod, p) if prod.shape[0] else 0
            Rn = dims[n] - int(C2[n].shape[0])
            # relations: the left kernel of red (rows over the monomials)
            if red.shape[0]:
                ker = modp.Span(p, red.shape[0], base=np.ascontiguousarray(red.T)).kernel().T
            else:
                ker = np.zeros((0, 0), dtype=np.uint64)
            rels[n] = ker
            # the ideal generated by the lower relations, in degree n
            low = self._ideal_part(rels, mono_index, wts, n, below=True)
            if low.shape[0] and not (ker.shape[0] and modp.Span(p, ker.shape[1], base=ker).contains(low)):
                raise ArithmeticError(f"weight {n}: the ideal of the lower relations is not inside the relations (R is a "
                                      "commutative ring: inconsistent monomials or C_2)")
            minimal = int(ker.shape[0]) - (modp.rank(low, p) if low.shape[0] else 0)
            rec["dim_C"][str(n)] = dims[n]
            rec["C2_lower"][str(n)] = int(C2[n].shape[0])
            rec["R_upper"][str(n)] = Rn
            rec["products_span"][str(n)] = rk_prod
            rec["new_generators"][str(n)] = rk_all - rk_prod
            rec["relations"][str(n)] = int(ker.shape[0])
            rec["minimal_relations"][str(n)] = minimal
            log(f"   ring weight {n}: dim C {dims[n]}, C_2 >= {C2[n].shape[0]}, R <= {Rn}, products {rk_prod}, "
                f"relations {ker.shape[0]} ({minimal} minimal) [{time.time() - t0:.0f} s]")
            U.save(f"R{n}", {"C2": C2[n], "rels": ker, "words": [w for w, _ in mono[n]], "vecs": M,
                             "rec": {k: rec[k][str(n)] for k in rec}}, time.time() - t1)
        if qmax:
            # Above nmax there are no new relations: I_n = sum_i x_i I_{n - g_i}.  A monomial x_i w with w in a degree where the
            # ideal is everything, or with w itself such a monomial, lies in I_n ("dead"); the ideal is the span of the dead
            # monomials plus the rows x_i b (b in the part of I_{n - g_i} on the other, "live", monomials) cut to the live
            # monomials of degree n.  Only that part is kept: in the degrees where Q vanishes it is empty (in degree 18 of
            # No. 163 the whole ideal would be a 41417 x 41417 matrix).
            rec["Q"] = {}
            live = {}                                              # degree > nmax -> indices of its live monomials
            for n in range(nmax + 1, qmax + 1):
                words = _words(wts, n)
                mono_index[n] = {w: t for t, w in enumerate(words)}
                key = f"Q{n}"
                if U.done(key) and U.peek(key).get("Q") == 0:      # the ideal is everything: nothing to load
                    live[n], rels[n] = np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.uint64)
                    U.reused.append(key)
                    rec["Q"][str(n)] = 0
                    log(f"   Q_{n} = 0 (of {len(words)})")
                    continue

                def one(n=n, words=words):
                    lv, r_ = self._ideal_live(rels, live, mono_index, wts, n)
                    return {"live": lv, "rels": r_, "Q": len(lv) - int(r_.shape[0])}
                st = U(key, one)
                if "live" in st:
                    live[n], rels[n] = st["live"], st["rels"]
                else:                                              # a unit of the earlier form: the ideal on all monomials
                    live[n], rels[n] = np.arange(len(words), dtype=np.int64), st["rels"]
                rec["Q"][str(n)] = st["Q"]
                log(f"   Q_{n} = {st['Q']} (of {len(words)}; {len(live[n])} monomials outside the degrees where Q vanishes)")
        return rec

    def _ideal_live(self, rels, live, mono_index, wts, n):
        """The ideal of the relations in a degree n above the last degree with relations of its own: (live, B) with `live` the
        indices of the monomials of degree n not of the form x_i w, w a dead monomial of degree n - g_i (dead: in the ideal for
        this reason; in a degree with relations of its own no monomial is dead), and B a reduced basis, over the live monomials,
        of the ideal modulo the dead ones.  dim I_n = (number of dead monomials) + rank B."""
        idx = mono_index[n]
        N = len(idx)
        dead = np.zeros(N, dtype=bool)
        maps = []
        for i, g in enumerate(wts):
            m = n - g
            if m < 2 or m not in rels:
                continue
            src = [None] * len(mono_index[m])
            for w, t in mono_index[m].items():
                src[t] = w
            tcol = np.array([idx[tuple(sorted((i,) + w))] for w in src], dtype=np.int64)       # x_i * (monomial t of degree m)
            lv = live.get(m)                                                                  # None: every monomial is live
            if lv is not None:
                gone = np.ones(len(src), dtype=bool)
                gone[lv] = False
                dead[tcol[gone]] = True
            maps.append((m, tcol if lv is None else tcol[lv]))
        lv_n = np.flatnonzero(~dead)
        pos = np.full(N, -1, dtype=np.int64)
        pos[lv_n] = np.arange(len(lv_n))
        sp = modp.Span(self.p, len(lv_n), cap=len(lv_n))
        for m, cols in maps:
            R = rels[m]
            if R.shape[0] == 0 or len(lv_n) == 0:
                continue
            to = pos[cols]                                         # column of R -> live column of degree n (-1: dead)
            keep = np.flatnonzero(to >= 0)
            step = max(1, 50_000_000 // max(1, len(lv_n)))
            for r0 in range(0, R.shape[0], step):
                M = np.zeros((min(step, R.shape[0] - r0), len(lv_n)), dtype=np.uint64)
                M[:, to[keep]] = R[r0:r0 + step][:, keep]
                sp.append(M)
        B = sp.basis if sp.rank() else np.zeros((0, len(lv_n)), dtype=np.uint64)
        return lv_n, np.ascontiguousarray(B)

    def _ideal_part(self, rels, mono_index, wts, n, below=True):
        """The degree-n part of the ideal generated by the relations of degree < n: the rows x_i * r (r a relation or an
        element of the ideal of degree n - wt x_i), over the monomials of degree n."""
        if n not in mono_index:
            mono_index[n] = {w: t for t, w in enumerate(_words(wts, n))}
        idx = mono_index[n]
        rows = []
        for i, g in enumerate(wts):
            m = n - g
            if m < 2 or m not in rels or rels[m].shape[0] == 0:
                continue
            src = {t: w for w, t in mono_index[m].items()}
            R = rels[m]
            M = np.zeros((R.shape[0], len(idx)), dtype=np.uint64)
            for t in range(R.shape[1]):
                col = R[:, t]
                if not col.any():
                    continue
                M[:, idx[tuple(sorted((i,) + src[t]))]] = (M[:, idx[tuple(sorted((i,) + src[t]))]] + col) % np.uint64(self.p)
            rows.append(M)
        if not rows:
            return np.zeros((0, len(idx)), dtype=np.uint64)
        sp = modp.Span(self.p, len(idx))
        for M in rows:
            sp.append(M)
        return sp.basis

    def act(self, X, g, m, k, src):
        """x_(m) s as rows over V_K[k + g - m - 1] (the rows of X are vectors of weight g, src rows over V_K[k])."""
        return self._act(X, g, m, k, src)

    def act_coords(self, n, X, g, m, k, src, block_bytes=2 << 30, pieces=None):
        """coords(n, act(X, g, m, k, src)) (n = k + g - m - 1) without the full rows over V_K[n]: the images in the transposed
        layout, the pivot rows of W[n] taken before the transpose, the sources in blocks of about block_bytes of images.
        With `pieces` the mode table is not built as a whole (and not cached): the images are summed over the tables of that
        many groups of the acting states (_table_pieces); the result is the same."""
        X = np.atleast_2d(X)
        nt = self.size(n)
        self.coords(n, np.zeros((0, nt), dtype=np.uint64))           # the pivots of W[n]
        piv = self._piv[n]
        if pieces and nt and src.shape[0]:
            L, pp = X.shape[0], np.uint64(self.p)
            step = max(1, int(block_bytes // (8 * L * nt)))
            res = np.zeros((L, src.shape[0], len(piv)), dtype=np.uint64)
            for tr in self._table_pieces(g, m, k, pieces):
                for s0 in range(0, src.shape[0], step):
                    o = modp.apply_t(tr, X, np.ascontiguousarray(src[s0:s0 + step].T), nt, self.p)[:, piv, :]
                    blk = res[:, s0:s0 + step]
                    blk += o.transpose(0, 2, 1)
                    blk %= pp
                    del o
                del tr
            return res.reshape(-1, len(piv))
        tr = self.table(g, m, k) if nt else None
        L = X.shape[0]
        if tr is None or src.shape[0] == 0:
            return np.zeros((0, len(piv)), dtype=np.uint64)
        step = max(1, int(block_bytes // (8 * L * nt)))
        out = []
        for s0 in range(0, src.shape[0], step):
            o = modp.apply_t(tr, X, np.ascontiguousarray(src[s0:s0 + step].T), nt, self.p)     # L x nt x kk
            o = o[:, piv, :]
            out.append(np.ascontiguousarray(o.transpose(0, 2, 1)).reshape(L, -1, len(piv)))
            del o
        res = np.concatenate(out, axis=1) if len(out) > 1 else out[0]
        return res.reshape(-1, len(piv))


def _projector_coefficients(n, p):
    """a_0 .. a_{n-1} modulo p: P = sum_k a_k L_-1^k L_1^k is the projector of the states of weight n >= 1 of a positive-energy
    sl2-module onto ker L_1 along L_-1 V[n-1].  On L_-1^j q (q quasi-primary of weight n - j), L_-1^k L_1^k acts by
    c(j, k) = prod_{i < k} (j - i)(2n - j - i - 1); the a_k solve sum_k a_k c(j, k) = delta_{j0} (triangular, exactly)."""
    from fractions import Fraction

    def c(j, k):
        v = 1
        for i in range(k):
            v *= (j - i) * (2 * n - j - i - 1)
        return v
    a = [Fraction(1)]
    for j in range(1, n):
        a.append(-sum(a[k] * c(j, k) for k in range(j)) / c(j, j))
    return [x.numerator % p * pow(x.denominator, -1, p) % p for x in a]


def _sketch(n, d, p, rng, nnz=4):
    """A sparse random d x n matrix modulo p (nnz entries per column), as (rows, cols, values)."""
    rows = rng.integers(0, d, size=(n, nnz)).ravel()
    cols = np.repeat(np.arange(n), nnz)
    vals = rng.integers(1, p, size=n * nnz).astype(np.uint64)
    return d, rows.astype(np.int64), cols.astype(np.int64), vals


def _apply_sketch(Sk, V, p):
    """The rows of V times the transpose of the sketch: (k x n) -> (k x d), modulo p (p < 2^31; accumulated per entry)."""
    d, rows, cols, vals = Sk
    out = np.zeros((V.shape[0], d), dtype=np.uint64)
    pp = np.uint64(p)
    nnz = len(rows) // max(1, V.shape[1])
    for t in range(nnz):                              # entry t of every column; rows hit twice are summed (reduceat)
        sel = slice(t, None, nnz)
        r, c, v = rows[sel], cols[sel], vals[sel]
        contrib = (V[:, c] * v[None, :]) % pp       # k x n
        for start in range(0, len(r), 1 << 16):
            rr = r[start:start + (1 << 16)]
            cc = contrib[:, start:start + (1 << 16)]
            # out[:, rr] += cc with repeated rr: through a sorted reduction
            order = np.argsort(rr, kind="stable")
            rs = rr[order]
            uniq, first = np.unique(rs, return_index=True)
            sums = np.add.reduceat(cc[:, order] % pp, first, axis=1) % pp if len(uniq) else None
            if sums is not None:
                out[:, uniq] = (out[:, uniq] + sums) % pp
    return out


class _Echelon32:
    """A row echelon basis modulo p in a preallocated array of 3-byte entries (p < 2^24) or 4-byte entries (p < 2^31), appended in
    batches: each batch is reduced against the earlier batches in order and brought to reduced form internally, so a later
    reduction runs batch by batch (each batch unpacked to 64 bits only while it is used).  append(M) returns the indices of the
    rows of M that raised the rank."""

    def __init__(self, p, ncols, maxrank):
        if p >= 2 ** 31:
            raise ValueError("p < 2^31")
        self.p, self.n = p, ncols
        self.packed = p < 2 ** 24
        shape = (max(maxrank, 1), ncols)
        self.B = np.zeros(shape + (3,), dtype=np.uint8) if self.packed else np.zeros(shape, dtype=np.uint32)
        self.batches = []                             # (start, end, pivots)
        self.r = 0

    def _get(self, s_, e_):
        if not self.packed:
            return np.asarray(self.B[s_:e_], dtype=np.uint64)
        b = self.B[s_:e_].astype(np.uint64)
        return b[..., 0] | (b[..., 1] << np.uint64(8)) | (b[..., 2] << np.uint64(16))

    def _put(self, s_, N):
        if not self.packed:
            self.B[s_:s_ + N.shape[0]] = N.astype(np.uint32)
            return
        self.B[s_:s_ + N.shape[0], :, 0] = (N & np.uint64(255)).astype(np.uint8)
        self.B[s_:s_ + N.shape[0], :, 1] = ((N >> np.uint64(8)) & np.uint64(255)).astype(np.uint8)
        self.B[s_:s_ + N.shape[0], :, 2] = ((N >> np.uint64(16)) & np.uint64(255)).astype(np.uint8)

    def reduce(self, M):
        M = np.array(M, dtype=np.uint64) % np.uint64(self.p)
        for s_, e_, piv in self.batches:
            if not M.any():
                break
            M = modp.reduce(M, self._get(s_, e_), piv, self.p)
        return M

    def append(self, M):
        R = self.reduce(M)
        nz = np.nonzero(np.any(R != 0, axis=1))[0]
        if len(nz) == 0:
            return []
        R = R[nz]
        room = self.B.shape[0] - self.r
        _, piv_rows = modp.rref(np.ascontiguousarray(R.T), self.p)
        sel = [int(i) for i in piv_rows][:room]
        if not sel:
            return []
        N, npiv = modp.rref(R[sel], self.p)
        k = N.shape[0]
        self._put(self.r, N)
        self.batches.append((self.r, self.r + k, np.asarray(npiv, dtype=np.int64)))
        self.r += k
        return [int(nz[i]) for i in sel]


def _echelon_pivots(B, rows=512):
    """The pivot columns of B if B is a reduced echelon basis (rows in pivot order, B[:, piv] = I), else None; by blocks of
    rows, without a copy of B (the raising spans are stored in this form, and rref would copy the whole basis)."""
    r = B.shape[0]
    piv = np.empty(r, dtype=np.int64)
    for a in range(0, r, rows):
        blk = B[a:a + rows]
        nz = blk != 0
        if not nz.any(axis=1).all():
            return None
        piv[a:a + rows] = np.argmax(nz, axis=1)
    if r > 1 and not (np.diff(piv) > 0).all():
        return None
    for a in range(0, r, rows):
        sub = B[a:a + rows][:, piv]
        k = sub.shape[0]
        if not (sub[np.arange(k), a + np.arange(k)] == 1).all() or np.count_nonzero(sub) != k:
            return None
    return piv


def _by_pivot(B):
    """The rows of a reduced echelon basis in the order of their pivots (the basis is then unique for the row space)."""
    if B.shape[0] == 0:
        return B
    return np.ascontiguousarray(B[np.argsort(np.argmax(B != 0, axis=1), kind="stable")])


def _words(wts, n):
    """The sorted words (multisets of generator indices) of weight n."""
    out = []

    def rec(start, rem, acc):
        if rem == 0:
            out.append(tuple(acc))
            return
        for i in range(start, len(wts)):
            if wts[i] <= rem:
                rec(i, rem - wts[i], acc + [i])
    rec(0, n, [])
    return out


def _mulmod(A, B, p, rows=4096):
    """A B modulo p (uint64 arrays).  For p < 2^21: exact float64 products (chunked.mulmod, BLAS), in blocks of `rows` rows of A
    so that the float copies stay small; otherwise through the reduction kernel (about fifty times slower on the matrices of
    several thousand rows of the Zhu algebra of No. 163, whose first step is these products)."""
    if p < chunked.P_MAX and A.shape[1] <= (1 << 20) and A.size and B.size:
        pp = np.uint64(p)
        Bf = np.asarray(B % pp if int(B.max()) >= p else B, dtype=np.float64)
        out = np.empty((A.shape[0], B.shape[1]), dtype=np.uint64)
        for a in range(0, A.shape[0], rows):
            blk = A[a:a + rows]
            if int(blk.max()) >= p:
                blk = blk % pp
            out[a:a + rows] = chunked.mulmod(blk, Bf, p)
        return out
    k, r = A.shape
    n = B.shape[1]
    M = np.zeros((k, r + n), dtype=np.uint64)
    M[:, :r] = A
    E = np.zeros((r, r + n), dtype=np.uint64)
    E[:, :r] = np.eye(r, dtype=np.uint64)
    E[:, r:] = (np.uint64(p) - B % np.uint64(p)) % np.uint64(p)
    return np.ascontiguousarray(modp.reduce(M, E, np.arange(r, dtype=np.int64), p)[:, r:])
