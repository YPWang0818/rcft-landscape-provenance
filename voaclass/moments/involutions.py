"""Fixed subalgebras of involutions, and centralizers of root sl_2's, of simple Lie algebras (dimensions; exact).

Inner involutions.  Every inner automorphism of finite order of a simple Lie algebra g is conjugate to exp(2 pi i ad x) with
x in the Cartan subalgebra; it has order <= 2 exactly when alpha(x) is in (1/2) Z for every root, and x matters modulo the
coweight lattice.  So the inner involutions are represented by x = (1/2) sum_i e_i omega_i^vee, e in {0, 1}^rank, and the fixed
subalgebra is the Cartan subalgebra plus the root spaces with alpha(x) an integer:

        dim g^theta = rank + #{roots alpha = sum c_i alpha_i : sum e_i c_i even}.

All involutions of so(N), N >= 5.  For N != 8 every automorphism of so(N) is conjugation by an element g of O(N), and for
N = 8 the outer automorphism group S_3 has three involutions, conjugate to each other, one of which is the class of the
elements of O(8) of determinant -1; so every involution of so(8) is conjugate in Aut(so(8)) to conjugation by some g in O(8).  Ad(g) is an involution iff g^2 = +-1:
g = diag(-1^p, 1^(N-p)) up to conjugacy, or (N even) a complex structure J.  The fixed dimension is (dim + tr Ad(g)) / 2, and
it is computed here from the action of g on the basis E_ij - E_ji of the antisymmetric matrices, in integer arithmetic.
"""
from .. import affine


def _roots(series, n):
    rd = affine.root_data(series, n)
    pos = [tuple(a) for a in rd.pos_roots]
    return rd, pos + [tuple(-c for c in a) for a in pos]


def inner_involution_dimensions(series, n=None):
    """{dimension of the fixed subalgebra: number of e in {0,1}^rank giving it} over all inner automorphisms theta with
    theta^2 = 1 (e = 0 is the identity, dimension dim g)."""
    rd, roots = _roots(series, n)
    out = {}
    for e in range(2 ** rd.rank):
        bits = [(e >> i) & 1 for i in range(rd.rank)]
        dim = rd.rank + sum(1 for a in roots if sum(b * c for b, c in zip(bits, a)) % 2 == 0)
        out[dim] = out.get(dim, 0) + 1
    return dict(sorted(out.items()))


def orthogonal_involution_dimensions(N):
    """{dimension of the fixed subalgebra: description} over the involutions Ad(g) of so(N), g in O(N) with g^2 = +-1 (module
    docstring: for every N these are all involutions of so(N) up to conjugacy in Aut(so(N)))."""
    basis = [(i, j) for i in range(N) for j in range(i + 1, N)]
    index = {b: t for t, b in enumerate(basis)}

    def fixed_dim(g):                               # g: signed permutation matrix as (image index, sign) per column
        # Ad(g)(E_ij - E_ji) = s_i s_j (E_{p(i) p(j)} - E_{p(j) p(i)})
        M = [[0] * len(basis) for _ in basis]
        for (i, j), t in index.items():
            (pi, si), (pj, sj) = g[i], g[j]
            a, b, sign = (pi, pj, si * sj) if pi < pj else (pj, pi, -si * sj)
            M[index[(a, b)]][t] = sign
        sq = [[sum(M[x][z] * M[z][y] for z in range(len(basis))) for y in range(len(basis))] for x in range(len(basis))]
        assert all(sq[x][y] == (x == y) for x in range(len(basis)) for y in range(len(basis))), "not an involution"
        tr = sum(M[t][t] for t in range(len(basis)))
        assert (len(basis) + tr) % 2 == 0
        return (len(basis) + tr) // 2
    out = {}
    for p in range(N // 2 + 1):
        g = [(i, -1 if i < p else 1) for i in range(N)]
        out.setdefault(fixed_dim(g), []).append("identity" if p == 0 else f"so({p}) + so({N - p})")
    if N % 2 == 0:
        g = [(i + 1, 1) if i % 2 == 0 else (i - 1, -1) for i in range(N)]          # J e_{2a} = e_{2a+1}, J e_{2a+1} = -e_{2a}
        out.setdefault(fixed_dim(g), []).append(f"u({N // 2})")
    return dict(sorted(out.items()))


def root_sl2_centralizer(series, n=None):
    """The centralizer of the sl_2 of a long root alpha in g: the kernel of alpha in the Cartan subalgebra and the root spaces
    of the roots beta with beta + alpha and beta - alpha not roots and (beta, alpha) = 0.  Returns {"dim", "rank", "roots":
    the number of such beta}; exact."""
    rd, roots = _roots(series, n)
    rootset = set(roots)
    alpha = max(rd.pos_roots, key=sum)                                             # the highest root is long
    comm = [b for b in roots if rd.inner(b, alpha) == 0
            and tuple(x + y for x, y in zip(b, alpha)) not in rootset and tuple(x - y for x, y in zip(b, alpha)) not in rootset]
    return {"dim": rd.rank - 1 + len(comm), "rank": rd.rank - 1, "roots": len(comm)}
