"""The input of stage A: the modular data of rank <= 12 of the Anyon Atlas (data/atlas/), read exactly.

    records(rank)        -> the Atlas records of one rank (JSON objects of data/atlas/bosonic-rank-RR-exact.json.gz)
    Datum                -> one modular datum: Atlas id, rank, S-hat and T exactly in Q(zeta_N), spins, fusion rules, c mod 8
    data(ranks)          -> every bosonic record of the given ranks as a Datum (rank <= 12: 2795 records)
    check(d)             -> the modular-data axioms, exactly (the list of failed checks; empty when all hold):
                              S-hat symmetric, S-hat_00 = 1, T_00 = 1;
                              S-hat conj(S-hat) = D^2 I with D^2 = sum_i |S-hat_0i|^2 (unitarity of S = S-hat / D);
                              S-hat^2 = D^2 C with C an involutive permutation fixing 0 (charge conjugation);
                              Verlinde: S-hat_0m sum_k N_ij^k S-hat_km = S-hat_im S-hat_jm for the Atlas fusion rules;
                              (S-hat T)^3 = p+ S-hat^2 with the Gauss sum p+ = sum_i S-hat_0i^2 theta_i (when S-hat_0i is real);
                              c mod 8: p+^2 = D^2 exp(2 pi i c/4) exactly, and p+ exp(-2 pi i c/8) > 0 (a ball; it is +-D)
    positive_dimensions(d) -> every quantum dimension d_i = S-hat_0i is real and > 0 (exact reality, ball positivity)
    selection()          -> the data of rank <= 12 with positive quantum dimensions: 614, each with c in (0, 8] and the flag
                            in_window (rank >= 2 and 1 < c <= 8: 542); the other 72 are settled by the literature
                            (rank 1: V_E8; c <= 1)

    python -m voaclass.stage_a.atlas [--check]   counts, and with --check the axioms of every selected datum
"""
import functools
import gzip
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction

from flint import arb

from .cyclotomic import Field, conductor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATLAS = os.path.join(ROOT, "data", "atlas")
_T = re.compile(r"^\s*(?:E\((\d+)/(\d+)\)|1)\s*$")


@functools.lru_cache(maxsize=None)
def records(rank):
    with gzip.open(os.path.join(ATLAS, f"bosonic-rank-{rank:02d}-exact.json.gz")) as f:
        return json.load(f)["records"]


@functools.lru_cache(maxsize=None)
def field_of(N):
    return Field(N)


@dataclass
class Datum:
    atlas_id: str
    rank: int
    c_mod8: Fraction                 # in [0, 8)
    S_strings: list                  # the Atlas entries of S-hat (S-hat_00 = 1)
    T_strings: list                  # the Atlas diagonal of T
    fusion: list                     # [i, j, k, N_ij^k] with i <= j (Atlas, lift 1)
    positive_flag: bool              # the Atlas property "positiveDimensions"
    global_dimension_squared: str    # the Atlas expression of D^2 (for orientation)
    realizations: list = field(default_factory=list)
    condensable: list = field(default_factory=list)   # multiplicity vectors of the Atlas algebras marked "guaranteed"
                                                      # whose condensate has rank 1 (candidates for Lagrangian algebras;
                                                      # validated exactly before use, exclude.lagrangian_algebras)
    N: int = 0                       # a conductor of S-hat and T

    def __post_init__(self):
        self.N = conductor([s for row in self.S_strings for s in row] + list(self.T_strings))

    @property
    def F(self):
        return field_of(self.N)

    @functools.cached_property
    def S(self):
        """S-hat as a matrix of elements of Q(zeta_N)."""
        return [[self.F.parse(s) for s in row] for row in self.S_strings]

    @functools.cached_property
    def spins(self):
        """h_i mod 1 in [0, 1), from T = diag exp(2 pi i h_i)."""
        out = []
        for s in self.T_strings:
            m = _T.match(s)
            if not m:
                raise ValueError(f"{self.atlas_id}: T entry {s!r} is not a root of unity")
            out.append(Fraction(int(m.group(1)), int(m.group(2))) % 1 if m.group(1) else Fraction(0))
        return out

    @property
    def c(self):
        """The central charge in (0, 8] congruent to c mod 8."""
        return self.c_mod8 if self.c_mod8 > 0 else Fraction(8)

    @property
    def in_window(self):
        return self.rank >= 2 and 1 < self.c <= 8

    def fusion_tensor(self):
        r = self.rank
        Nt = [[[0] * r for _ in range(r)] for _ in range(r)]
        for i, j, k, n in self.fusion:
            Nt[i][j][k] = Nt[j][i][k] = n
        return Nt

    def name(self):
        """The first realization the Atlas names (LaTeX), or None."""
        return self.realizations[0]["latex"] if self.realizations else None


def from_record(rec):
    ident = rec["identifiers"]
    md = rec["modularData"]
    assert md.get("tEncoding", "diagonal") == "diagonal"
    props = rec["propertiesAndRealizations"]
    lift = rec["fusionRules"]["lifts"][0]
    assert lift["lift"] == 1
    return Datum(atlas_id=rec["id"], rank=int(ident["rank"]), c_mod8=Fraction(ident["centralCharge"]) % 8,
                 S_strings=md["S"], T_strings=md["T"], fusion=[list(x) for x in lift["coefficients"]],
                 positive_flag=bool(props.get("positiveDimensions")),
                 global_dimension_squared=ident.get("globalDimensionSquared", ""),
                 realizations=props.get("realizations", []),
                 condensable=[list(a["multiplicities"])
                              for a in rec.get("condensations", {}).get("condensation", {}).get("algebras", [])
                              if a.get("flags", {}).get("guaranteed") and any(k.get("rank") == 1 for k in a.get("condensates", []))])


def data(ranks=range(1, 13)):
    return [from_record(r) for rank in ranks for r in records(rank)]


def positive_dimensions(d, prec=128):
    F = d.F
    for x in d.S[0]:
        if not F.is_real(x):
            return False
        if not F.to_acb(x, prec).real > 0:
            return False
    return True


def check(d, prec=128):
    """The failed axioms of d (exact; see the module docstring).  An empty list means every check holds."""
    F, S, r = d.F, d.S, d.rank
    fails = []
    if any(S[i][j] != S[j][i] for i in range(r) for j in range(i)):
        fails.append("S-hat symmetric")
    if S[0][0] != F.one or d.spins[0] != 0:
        fails.append("S-hat_00 = 1, theta_0 = 1")
    D2 = F.zero
    for x in S[0]:
        D2 = D2 + F.mul(x, F.conj(x))
    D2 = D2 % F.phi
    Sbar = [[F.conj(x) for x in row] for row in S]
    U = F.matmul(S, Sbar)
    if any(U[i][j] != (D2 if i == j else F.zero) for i in range(r) for j in range(r)):
        fails.append("S-hat conj(S-hat) = D^2 I")
    S2 = F.matmul(S, S)
    C = []
    for i in range(r):
        nz = [j for j in range(r) if S2[i][j] != 0]
        if len(nz) != 1 or S2[i][nz[0]] != D2:
            fails.append("S-hat^2 = D^2 C")
            break
        C.append(nz[0])
    else:
        if C[0] != 0 or any(C[C[i]] != i for i in range(r)):
            fails.append("C an involution fixing 0")
    Nt = d.fusion_tensor()
    for i in range(r):
        for j in range(i, r):
            for m in range(r):
                lhs = F.zero
                for k in range(r):
                    if Nt[i][j][k]:
                        lhs = lhs + Nt[i][j][k] * S[k][m]
                if F.mul(S[0][m], lhs % F.phi) != F.mul(S[i][m], S[j][m]):
                    fails.append(f"Verlinde ({i},{j},{m})")
                    break
            else:
                continue
            break
        else:
            continue
        break
    theta = [F.e(h) for h in d.spins]
    if all(F.is_real(x) for x in S[0]):
        pplus = F.zero
        for x, t in zip(S[0], theta):
            pplus = pplus + F.mul(F.mul(x, x), t)
        pplus = pplus % F.phi
        ST = [[F.mul(S[i][j], theta[j]) for j in range(r)] for i in range(r)]
        ST3 = F.matmul(F.matmul(ST, ST), ST)
        if any(ST3[i][j] != F.mul(pplus, S2[i][j]) for i in range(r) for j in range(r)):
            fails.append("(S-hat T)^3 = p+ S-hat^2")
        # c mod 8 from the Gauss sum, in a field that contains exp(2 pi i c/8)
        import math
        M = math.lcm(d.N, (d.c_mod8 / 8).denominator)
        G = field_of(M)
        S0 = [G.parse(s) for s in d.S_strings[0]]
        th = [G.e(h) for h in d.spins]
        pp = G.zero
        for x, t in zip(S0, th):
            pp = pp + G.mul(G.mul(x, x), t)
        pp = pp % G.phi
        DD = G.zero
        for x in S0:
            DD = DD + G.mul(x, x)
        DD = DD % G.phi
        if G.mul(pp, pp) != G.mul(DD, G.e(d.c_mod8 / 4)):
            fails.append("p+^2 = D^2 exp(2 pi i c/4)")
        else:
            z = G.to_acb(G.mul(pp, G.conj(G.e(d.c_mod8 / 8))), prec)
            if not z.real > 0:
                fails.append("p+ exp(-2 pi i c/8) > 0")
    else:
        fails.append("S-hat_0i real (pseudo-unitary normalisation)")
    return fails


@functools.lru_cache(maxsize=None)
def selection():
    """The data of rank <= 12 with positive quantum dimensions (exact reality, ball positivity), in Atlas order (a tuple,
    computed once)."""
    out = []
    for d in data():
        pos = positive_dimensions(d)
        if pos != d.positive_flag:
            raise AssertionError(f"{d.atlas_id}: positive dimensions {pos}, Atlas flag {d.positive_flag}")
        if pos:
            out.append(d)
    return tuple(out)


@functools.lru_cache(maxsize=None)
def window():
    """{atlas_id: Datum} of the 542 data with rank >= 2 and 1 < c <= 8."""
    return {d.atlas_id: d for d in selection() if d.in_window}


def main(argv):
    t0 = time.time()
    sel = selection()
    win = [d for d in sel if d.in_window]
    print(f"{sum(len(records(r)) for r in range(1, 13))} bosonic records of rank <= 12; {len(sel)} with positive quantum dimensions; "
          f"{len(win)} with rank >= 2 and 1 < c <= 8 ({time.time() - t0:.1f} s)")
    if "--check" in argv:
        bad = 0
        for d in sel:
            f = check(d)
            if f:
                bad += 1
                print(d.atlas_id, f)
        print(f"axioms: {len(sel) - bad} of {len(sel)} pass ({time.time() - t0:.1f} s)")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
