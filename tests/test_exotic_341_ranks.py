"""No. 341: the deterministic upper bounds of Lemma ex341-ranks (voaclass.exotic.c341_ranks) and the rank bound itself (c-src/ranks)."""
import copy

import flint
import numpy as np
import pytest
import scipy.sparse as sps

from voaclass.exotic import c341_ranks as R
from voaclass.exotic import ranks

P = 16777141


def _product(n, k, rng):
    """A random sparse n x n matrix of rank at most n - k modulo P."""
    def part(a, b):
        M = sps.random(a, b, 4 / n, random_state=rng, format="csr")
        return sps.csr_matrix((rng.integers(1, P, M.nnz), M.indices, M.indptr), shape=M.shape)
    A = part(n, n - k) @ part(n - k, n)
    A.data %= P
    A.eliminate_zeros()
    return A.tocsr()


@pytest.mark.parametrize("n,k", [(50, 5), (300, 11)])
def test_bound_never_exceeds_the_rank(n, k):
    A = _product(n, k, np.random.default_rng(n))
    rank = flint.nmod_mat(n, n, A.toarray().ravel().tolist(), P).rank()
    for seed in range(3):
        r = ranks.bound(A, P, seed)
        assert 2 * r["complexity"] <= r["length"] and r["complexity"] <= rank


def test_nilpotent_gives_a_weak_but_true_bound():
    """D is random, so a nilpotent matrix keeps a small complexity: the bound may be weak, never wrong."""
    n = 40
    A = sps.csr_matrix((np.ones(n - 1, dtype=np.int64), (range(n - 1), range(1, n))), shape=(n, n))
    assert ranks.bound(A, P, 1)["complexity"] <= n - 1


def test_terms_against_python_integers():
    A, rng = _product(60, 3, np.random.default_rng(0)), np.random.default_rng(1)
    D, u, x = (rng.integers(1, P, 60).astype(np.uint32) for _ in range(3))
    y, M, want = x.astype(object), A.toarray().astype(object), []
    for _ in range(6):
        y = M.dot(D.astype(object) * y % P) % P
        want.append(int(u.astype(object).dot(y) % P))
    assert ranks.terms(A, P, D, u, x, 6, threads=2)[0].tolist() == want


def test_a_corrupted_output_is_rejected(tmp_path):
    A = _product(120, 4, np.random.default_rng(3))
    n, D, u, x = ranks._setup(A, P, 1)[1:5]
    s, y = ranks.terms(A, P, D, u, x, 2 * n + ranks.MARGIN)

    def write(s):
        with open(tmp_path / "o", "wb") as f:
            for a, t in (([len(s)], np.int64), (y, np.uint32), (s, np.uint32)):
                np.asarray(a, dtype=t).tofile(f)
        return ranks.import_job(A, P, 1, tmp_path / "o", recheck=20)
    assert write(s) == ranks.bound(A, P, 1)
    for bad in (s[:-1], np.where(np.arange(len(s)) == 150, s ^ 1, s), np.where(np.arange(len(s)) == 3, s ^ 1, s)):
        with pytest.raises(ArithmeticError):
            write(bad)


def test_inclusion():
    assert R.inclusion()


@pytest.mark.parametrize("sector", ["v", "s", "c"])
def test_sectors(sector):
    r = R.bounds(sector, 3)
    assert (r["states"], r["restricted"]) == (4248, 1616) and r["dim"]["nullity_at_most"] == 4


def test_record():
    rec = R.record()
    assert R.check(rec)
    for change in ({"complexity": 1, "nullity_at_most": -1}, {"complexity": -1, "nullity_at_most": 1}, {"length": -1}):
        bad = copy.deepcopy(rec)
        for k, v in change.items():
            bad["blocks"][0]["dim"][k] += v
        assert not R.check(bad)
    assert not R.check({**rec, "blocks": rec["blocks"][1:]})
    bad = copy.deepcopy(rec)
    bad["blocks"][-1]["restricted"] -= 1
    assert not R.check(bad)


@pytest.mark.slow
def test_weight_4():
    r = R.bounds("0", 4)
    assert (r["dim"]["nullity_at_most"], r["kerLA"]["nullity_at_most"]) == (7, 3)
