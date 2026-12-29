"""Simple Lie algebras for stage B: names, integrable modules with their dimension, Dynkin index and conformal weight, and
the vacuum characters of the affine vertex operator algebras.  Everything is exact (voaclass.affine: root data in rational
coordinates, long roots of norm 2).

    TYPES(max_dim)          [(name, dim, h)] the simple Lie algebras of dimension <= max_dim, each class once
    root(name)              root data of "A1", ..., "E8"
    irreps(name, max_dim)   the non-trivial irreducible modules of dimension <= max_dim: Irrep(hw, dim, index, cas, level)
                            with index = dim (lambda, lambda + 2 rho) / dim g (the fundamental of sl(N) has index 1, the
                            adjoint 2 h^vee), cas = (lambda, lambda + 2 rho), level = (lambda, theta)
    weight(irrep, h, k)     the conformal weight cas / (2 (k + h)) of L(lambda) at level k
    c_sug(dim, h, k)        k dim / (k + h)
    vacuum(name, k, N)      the character of L_g(k) through q^N (k = None: the universal affine vacuum module, which agrees
                            with L_g(k) through q^k)
"""
from collections import namedtuple
from fractions import Fraction as F
from functools import lru_cache

from .. import affine
from ..moments.series import inv_phi_power
from ..stage_a.weightone import dim_two_theta, simple_types

Irrep = namedtuple("Irrep", "hw dim index cas level")
EXCEPTIONAL = ("G2", "F4", "E6", "E7", "E8")


def key(name):
    """("A", 3) or ("E8", None): the arguments of voaclass.affine.root_data."""
    return (name, None) if name in EXCEPTIONAL else (name[0], int(name[1:]))


@lru_cache(maxsize=None)
def root(name):
    return affine.root_data(*key(name))


@lru_cache(maxsize=None)
def TYPES(max_dim):
    return tuple(simple_types(max_dim))


def info(name):
    rd = root(name)
    return rd.dim, rd.h_dual


def c_sug(dim, h, k):
    return F(k * dim, k + h)


def null_dim(name):
    """dim L(2 theta): the null states of weight two of L_g(1)."""
    return dim_two_theta(name)


@lru_cache(maxsize=None)
def irreps(name, max_dim):
    """The non-trivial irreducible modules of dimension <= max_dim (dimension grows with every Dynkin label)."""
    rd = root(name)
    r = rd.rank
    zero = (0,) * r
    seen, frontier, out = {zero}, [zero], []
    while frontier:
        nxt = []
        for hw in frontier:
            for i in range(r):
                up = tuple(x + (j == i) for j, x in enumerate(hw))
                if up in seen:
                    continue
                d = affine.weyl_dimension(rd, up)
                if d > max_dim:
                    continue
                seen.add(up)
                nxt.append(up)
                lam = rd.weight(up)
                lr = tuple(a + 2 * b for a, b in zip(lam, rd.rho))
                cas = rd.inner(lam, lr)
                index = F(d) * cas / rd.dim
                assert index.denominator == 1
                level = sum(a * b for a, b in zip(up, rd.comarks))
                out.append(Irrep(up, d, int(index), cas, level))
        frontier = nxt
    return tuple(sorted(out, key=lambda p: (p.dim, p.hw)))


def weight(irrep, h, k):
    return irrep.cas / (2 * (k + h))


@lru_cache(maxsize=None)
def vacuum(name, k, N):
    """The vacuum character of L_g(k) (k = None: the universal one) through q^N, as a tuple of integers."""
    if k is None:
        return tuple(inv_phi_power(root(name).dim, N))
    rd = root(name)
    return tuple(affine.wzw_qseries(*key(name), (0,) * rd.rank, k, N))
