"""The forced spectra of Nos. 198, 368, 369 (voaclass.classify.spectra)."""
from voaclass import affine
from voaclass.classify import spectra


def test_affine_modules():
    for (alg, name, n, lam, dyn, k) in ((spectra.A1, "A", 1, (3,), (3,), 5), (spectra.G2, "G2", 2, (3, 2), (0, 1), 2)):
        ch = spectra._Affine.module(alg, lam, k, 3)
        dims = [sum(x for (m, _), x in ch.items() if m == d) for d in range(4)]
        ref = {tuple(affine.wzw_qseries(name, n, d, k, 3)[:4]) for d in {dyn, dyn[::-1]}}
        assert tuple(dims) in ref


def test_forced_spectra():
    r = spectra.verify()
    assert r["ok"], r
