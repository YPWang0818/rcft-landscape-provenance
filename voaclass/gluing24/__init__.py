"""Exclusion by the gluing principle with holomorphic hosts of central charge 24.

The modular datum B10-00303 (central charge 48/17; the datum of the D-type extension of su(2) at level 32) carries
several candidate character vectors.  They differ only in dim V_1 and in the leading coefficients (a, b) of the two
characters of weight 2/17 (the two modules into which the fixed point of the extension splits).  `verify(n)` decides which
triples (dim V_1; a, b) occur for a vertex operator algebra V on the datum.

The argument
------------
P = D8,3 + D8,3(J), the extension of L_so(16)(3) by its simple current J = 3 omega_8 of conformal weight 3, has central
charge 360/17 = 24 - 48/17, and its module category is the braid-reversed one (so(3)_16 x so(16)_3 in so(48)_1 is a
conformal dual pair, and P is the commutant of the D-type su(2)_32 in the lattice VOA of D24+).  By the gluing principle
V (x) P extends to a holomorphic VOA H of central charge 24 in which V and P are mutual commutants:

    H = sum_i V_i (x) P_i'          (V_i the modules of V, P_i' the paired modules of P, h(V_i) + h(P_i') integral).

(1) The rows of weight 2/17 are paired with the modules of P of weight = -2/17 mod 1: {omega_8, 2 omega_8} (weights 15/17,
    32/17) and {2 omega_7, 2 omega_1 + omega_8} (32/17, 32/17).  Hence the leading coefficient of a row is the number of
    affine highest-weight vectors of so(16)_3 in H of weight lambda at grade h_lambda + 2/17, for each constituent lambda
    of its partner:  a = #(omega_8, grade 1) = #(2 omega_8, grade 2),  b = #(2 omega_7, grade 2) = #(2 omega_1 + omega_8,
    grade 2).  dim V_1 = #(0, grade 1), and P inside H requires #(3 omega_8, grade 3) >= 1.  The embedding of so(16) in H
    is known only up to its outer automorphism, so the same numbers with omega_7 and omega_8 exchanged count as well.
(2) H_1 contains so(16) with Dynkin index 3.  On Schellekens' list this leaves D24,1, D16,1 E8,1, D8,1^3, E8,1^3,
    A15,1 D9,1 and E8,2 B8,1 (`schellekens`).
(3) In the holomorphic VOAs with H_1 = A15,1 D9,1 and E8,2 B8,1 no vector of weight 3 omega_8 or 3 omega_7 occurs at a
    grade <= 3: the bound L_0 >= h_lambda + (|mu|^2 - |lambda|^2) / 2k on the weights of an integrable module gives 13/4
    and 7/2 (`so16.weight_bound`).  So J is not in H.
(4) The other four are sums of modules of D8,1^3 (48 free fermions), and so(16) is the diagonal of the three blocks up to
    an outer automorphism in each block: four subalgebras per host, each with two labellings.  For all of them the numbers
    of (1) are computed exactly (`fermions`, `so16.highest_weight_vectors`).  The entries with J present have
        (dim V_1; a, b) = (3; 0, 0) in D24,1,   (1; 1, 1) in D16,1 E8,1,   (0; 0, 3) in D8,1^3,   (0; 3, 0) in E8,1^3
    and no other values (the twisted diagonals of D8,1^3 and E8,1^3, and half of those of D16,1 E8,1, contain no J).  A
    candidate with other numbers is not the character vector of a VOA.

What is computed and what is quoted
-----------------------------------
Computed, in exact integer / rational arithmetic: the rows and coefficients of the candidate; the modules of P, their
weights, and that their twists are the inverses of those of the datum; the enumeration (2) over the 71 algebras; the
bounds (3); the glue codes (closed, integral, 8 words) and dim H_n = 1, dim H_1, 196884, 21493760; every count in (4); as a
check of the counting routine, the complete decomposition of H_1, H_2, H_3 into irreducible representations of so(16) for
all sixteen subalgebras, whose dimensions add up to dim H_n.

Quoted from the literature: the gluing principle (it uses that the modular datum determines the modular tensor category
of V, and V unitary and strongly rational); that P realizes the braid-reversed category; Schellekens' list, its
completeness, and that a holomorphic VOA of central charge 24 with H_1 != 0 is determined by H_1 (so the four fermionic
hosts are the Niemeier lattice VOAs written as glue codes over D8,1^3); how so(16) embeds in a simple Lie algebra
(`schellekens.so16_copies`), which also gives the description of the subalgebras in (3) and (4); the bound on the weights
of an integrable module.

The vector with (dim V_1; a, b) = (0; 1, 2) is not a candidate: stage A drops it, because its glued character with P is
not that of a holomorphic VOA (doc/stage-a.md, step 3).  It is kept as `DROPPED` ("B10-00303/0,1,2", a vector of
data/stage_a/dropped.json): the argument above excludes it independently, by the embeddings.  The three candidates on the datum
have the other realized triples and are not excluded (controls).

    verify("B10-00303/0,1,2")   ->  {"candidate": "B10-00303/0,1,2", "argument": ..., "excluded": True, "details": {...}, ...}
"""
import itertools
import time
from fractions import Fraction

from .. import data
from . import fermions, schellekens, so16

ATLAS_ID = "B10-00303"
CENTRAL_CHARGE = Fraction(48, 17)
ROW_WEIGHT = Fraction(2, 17)
ARGUMENT = "gluing principle with the holomorphic hosts of central charge 24 (partner D8,3 extended by its spinor current)"
FERMIONIC = fermions.HOSTS
BOUNDED = ("A15,1 D9,1", "E8,2 B8,1")
DROPPED = ("B10-00303/0,1,2",)                 # excluded by this argument; dropped by stage A, not a candidate

__all__ = ["verify", "candidate_rows", "partner_pairing", "embedding_table", "decomposition_check", "DROPPED"]


def candidate_rows(cand):
    """The two characters of weight 2/17 of a candidate on the datum B10-00303: their positions (objects of spin 2/17 in the
    modular datum), and for each the coefficient of q^(2/17 - c/24), which is the first stored coefficient when the lowest
    weight of the row is 2/17 and 0 when it is 2/17 + (a positive integer).  Returns (rows, coefficients, dim V_1)."""
    if cand["atlas_id"] != ATLAS_ID or Fraction(cand["c"]) != CENTRAL_CHARGE:
        raise ValueError(f"candidate {cand['index']} is not on the datum {ATLAS_ID} at c = {CENTRAL_CHARGE}")
    spins = [Fraction(s) for s in data.datum(ATLAS_ID)["spins"]]
    h = [Fraction(x) for x in cand["h"]]
    assert all((x - s).denominator == 1 and x >= s for x, s in zip(h, spins))
    rows = [i for i, s in enumerate(spins) if s == ROW_WEIGHT]
    assert len(rows) == 2
    lead = [cand["characters"][i][0] if h[i] == ROW_WEIGHT else 0 for i in rows]
    assert h[0] == 0 and cand["characters"][0][0] == 1 and cand["characters"][0][1] == cand["n_1"]
    return rows, lead, cand["n_1"]


def partner_pairing():
    """The modules of P = D8,3 + D8,3(J) (`so16.partner_modules`) against the modular datum: checks that P has as many
    modules as the datum has objects, that the multisets {h mod 1} of P and {-spin mod 1} of the datum agree, and that
    c(P) + 48/17 = 24.  Returns the two modules of weight = -2/17 mod 1 as lists of (Dynkin labels, grade), the grade
    h_lambda + 2/17 being the L_0-eigenvalue in H at which the top of D8,3(lambda) meets the weight-2/17 space of its row."""
    mods = so16.partner_modules()
    spins = [Fraction(s) for s in data.datum(ATLAS_ID)["spins"]]
    if len(mods) != len(spins) or sorted(m["h_min"] % 1 for m in mods) != sorted((-s) % 1 for s in spins):
        raise ArithmeticError("the partner does not have the conjugate twists")
    if so16.partner_central_charge() + CENTRAL_CHARGE != 24:
        raise ArithmeticError("central charges do not add up to 24")
    paired = [m for m in mods if ((m["h_min"] + ROW_WEIGHT) % 1) == 0]
    assert len(paired) == 2
    return [[(lam, int(h + ROW_WEIGHT)) for lam, h in zip(m["weights"], m["h"])] for m in paired]


def _name(labels):
    terms = [(f"{a} " if a > 1 else "") + f"omega_{i + 1}" for i, a in enumerate(labels) if a]
    return " + ".join(terms) if terms else "0"


def embedding_table(fock=None):
    """The counts of step (4) for the four fermionic hosts: for each host, each of the four diagonal subalgebras
    (twist = (0, s_2, s_3): the outer automorphism of so(16) applied in the blocks with s_b = 1; twisting all three blocks
    gives the same subalgebra) and each of the two identifications of the subalgebra with the so(16) of P (labelling
    "identity", or "mirror": omega_7 <-> omega_8), the exact numbers of affine highest-weight vectors of so(16)_3

        J    = #(3 omega_8, grade 3)                     n_1  = #(0, grade 1)
        rows = [[#(omega_8, 1), #(2 omega_8, 2)], [#(2 omega_7, 2), #(2 omega_1 + omega_8, 2)]]

    (weights of P transported by the labelling).  An entry is a possible double commutant only if J >= 1; then (a, b) =
    (rows[0][0], rows[1][0]), and the two numbers within a row agree."""
    fock = fock or fermions.Fock(3)
    modules = partner_pairing()
    current = tuple(3 * x for x in so16.orthogonal((0,) * 7 + (1,)))
    out = []
    for name in FERMIONIC:
        for twist in itertools.product((0,), (0, 1), (0, 1)):
            host = fermions.Host(name, twist, fock)
            for labelling in ("identity", "mirror"):
                tr = so16.mirror if labelling == "mirror" else (lambda x: x)
                count = lambda lam2, n: so16.highest_weight_vectors(host, tr(tuple(lam2)), n)       # noqa: E731
                rows = [[count(so16.orthogonal(lam), n) for lam, n in m] for m in modules]
                J = count(current, 3)
                out.append({"host": name, "twist": list(twist), "labelling": labelling, "J": J, "n_1": count((0,) * 8, 1),
                            "rows": rows, "a": rows[0][0], "b": rows[1][0],
                            "consistent": all(len(set(r)) == 1 for r in rows), "double_commutant_possible": J >= 1})
    return out


def decomposition_check(fock=None):
    """Two checks of the counting routine on all sixteen (host, subalgebra) pairs, for the grades n = 1, 2, 3.

    finite: the multiplicity [H_n : lambda] of every irreducible representation of the diagonal so(16) is computed by the
        alternating sum over the finite Weyl group, for every dominant weight that can occur, and
        sum_lambda [H_n : lambda] dim(lambda) = dim H_n.
    affine: the number b(lambda, m) of affine highest-weight vectors is computed for every integrable weight of level 3
        and every grade m <= n, and
        sum_{m <= n} sum_lambda b(lambda, m) dim L_3(lambda)_{n - m} = dim H_n,
        with the graded dimensions of the integrable modules L_3(lambda) of so(16) from their exact characters.

    dim H_n = 1128 / 744 / 360 / 744, 196884, 21493760.  Returns a list of {"host", "twist", "irreps": the number of
    distinct irreducible representations per grade, "primaries": the number of affine highest-weight vectors per grade,
    "dims", "ok"}."""
    from .. import affine
    fock = fock or fermions.Fock(3)
    graded = {}

    def module_dims(lam2):
        if lam2 not in graded:
            graded[lam2] = affine.wzw_qseries("D", so16.RANK, so16.dynkin(lam2), so16.LEVEL, 3)
        return graded[lam2]

    out = []
    for name in FERMIONIC:
        for twist in itertools.product((0,), (0, 1), (0, 1)):
            host = fermions.Host(name, twist, fock)
            dims = host.dimensions()
            ok = dims[0] == 1 and dims[2:] == [196884, 21493760]
            irreps, primaries, total = [], [], [0] * 4
            total[0] = 1                                             # the vacuum module
            for n in (1, 2, 3):
                tot = cnt = prim = 0
                for lam2 in so16.dominant_weights(n):
                    m = so16.highest_weight_vectors(host, lam2, n, affine_count=False)
                    if m:
                        cnt += 1
                        tot += m * so16.dimension(lam2)
                    b = so16.highest_weight_vectors(host, lam2, n)
                    if b:
                        prim += b
                        for j, d in enumerate(module_dims(lam2)[:4 - n]):
                            total[n + j] += b * d
                ok = ok and tot == dims[n]
                irreps.append(cnt)
                primaries.append(prim)
            for j, d in enumerate(module_dims((0,) * 8)[1:], start=1):
                total[j] += d
            ok = ok and total == dims
            out.append({"host": name, "twist": list(twist), "irreps": irreps, "primaries": primaries, "dims": dims, "ok": ok})
    return out


def verify(index, check_decomposition=True):
    """Decide whether candidate `index` (on the datum B10-00303, c = 48/17) is excluded by the argument of the module
    docstring.  Steps, all exact:

      (1) the two rows of weight 2/17, their coefficients (a, b) at q^(2/17 - c/24) and dim V_1, from the candidate;
      (2) the algebras of Schellekens' list that admit so(16) of index 3: exactly the four fermionic hosts and
          A15,1 D9,1, E8,2 B8,1;
      (3) the bound: weights 3 omega_8, 3 omega_7 need grade > 3 in the two hosts that are not fermionic;
      (4) the table of `embedding_table`; the realized triples are those of the entries with J >= 1;
      (5) excluded  <=>  (2), (3) hold as stated and no entry with J >= 1 has n_1 = dim V_1 and {a, b} equal to the
          candidate's pair as a multiset (the two rows are exchanged by an automorphism of the datum, and an entry whose
          two numbers in a row disagree is tested with every choice).

    With check_decomposition (default) the complete decomposition of H_1, H_2, H_3 under every subalgebra is also
    computed and its dimension compared with dim H_n (`decomposition_check`); a failure raises."""
    t0 = time.perf_counter()
    cand = data.candidate(index)
    rows, lead, n1 = candidate_rows(cand)
    # (2)
    hosts = schellekens.hosts_with_so16(3)
    if set(hosts) != set(FERMIONIC) | set(BOUNDED) or any(len(d) != 1 for d in hosts.values()):
        raise ArithmeticError(f"unexpected hosts {hosts}")
    for name in FERMIONIC:
        if not fermions.check_code(fermions.glue_code(name)):
            raise ArithmeticError(f"glue code of {name}")
    # (3)
    current = tuple(3 * x for x in so16.orthogonal((0,) * 7 + (1,)))
    bound = so16.weight_bound([current, so16.mirror(current)], grade=3)
    # (4)
    fock = fermions.Fock(3)
    modules = partner_pairing()
    table = embedding_table(fock)
    realized = sorted({(e["n_1"], e["a"], e["b"], e["host"]) for e in table if e["double_commutant_possible"]})
    matches = [e for e in table if e["double_commutant_possible"] and e["n_1"] == n1
               and any(sorted(p) == sorted(lead) for p in itertools.product(*e["rows"]))]
    checks = None
    if check_decomposition:
        checks = decomposition_check(fock)
        if not all(c["ok"] for c in checks):
            raise ArithmeticError("the decomposition of H_n does not reproduce dim H_n")
    excluded = bool(bound["holds"]) and not matches
    details = {
        "atlas_id": ATLAS_ID, "c": str(CENTRAL_CHARGE), "n_1": n1,
        "rows": {"objects": rows, "weight": str(ROW_WEIGHT), "leading_coefficients": lead},
        "partner": {"algebra": "D8,3 + D8,3(3 omega_8)", "c": str(so16.partner_central_charge()),
                    "modules_paired_with_the_rows": [[{"weight": _name(lam), "grade_in_H": n} for lam, n in m]
                                                     for m in modules]},
        "hosts_with_so16_of_index_3": {k: [list(t) for t in v] for k, v in hosts.items()},
        "weight_bound": {"weights": ["3 omega_8", "3 omega_7"], "grade_needed_for_J": 3,
                         "lowest_possible_grade": {k: str(bound[k]) for k in BOUNDED}, "holds": bound["holds"]},
        "embeddings": table,
        "realized": [{"n_1": r[0], "a": r[1], "b": r[2], "host": r[3]} for r in realized],
        "matching_embeddings": matches,
        "decomposition_check": checks,
        "quoted": ["gluing principle (the modular datum determines the category; V unitary, strongly rational)",
                   "P = D8,3 + D8,3(J) realizes the braid-reversed category at c = 360/17",
                   "Schellekens' list of 71 algebras, its completeness, uniqueness of H given H_1",
                   "so(16) in a simple Lie algebra: vector representation (B, D: index 1 per copy; A: index 2), "
                   "regular D8 of E8",
                   "weights of an integrable module: L_0 >= h_lambda + (|mu|^2 - |lambda|^2) / 2k"],
    }
    return {"candidate": index, "argument": ARGUMENT, "excluded": excluded, "details": details,
            "seconds": time.perf_counter() - t0}
