"""The candidates excluded by the commutant residue test, and the weight-one Lie algebras each of them still allows.

INPUT DATA, not computed here.  For each candidate, `algebras` is the complete list of the reductive Lie algebras g (with
levels) that V_1 can be according to the tests that precede the residue test in the classification: the second-moment test
of the weight-one currents and the branching test (they are the subject of voaclass.moments; this package does not depend on
it).  The dimension of every algebra listed equals the number n_1 of weight-one states of the candidate (asserted when the
case is loaded).

`subalgebras` names, for each g, semisimple subalgebras U (products of simple ideals of g, with their levels) on which the
residue test is run; g is excluded as soon as one of them is.  `also` lists further U whose test is redundant for the
exclusion and is run on request only.
"""
from . import blocks

CASES = {
    199: {"algebras": [{"g": "A2,1 + u(1)^3", "subalgebras": [("A2,1",)]},
                       {"g": "B2,1 + u(1)", "subalgebras": [("B2,1",)]}]},
    397: {"algebras": [{"g": "C3,1", "subalgebras": [("C3,1",)]}]},
    "B12-00200/3,0,1": {"algebras": [{"g": "C3,1 + u(1)", "subalgebras": [("C3,1",)]}]},
    "B12-00200/0,1,0": {"algebras": [{"g": "C3,1 + u(1)", "subalgebras": [("C3,1",)]}]},
    "B12-00200/1,1,0": {"algebras": [{"g": "C3,1 + u(1)^2", "subalgebras": [("C3,1",)]}]},
    402: {"algebras": [{"g": "A1,1^5 + u(1)", "subalgebras": [("A1,1", "A1,1")]},
                       {"g": "A3,2 + u(1)", "subalgebras": [("A3,2",)]},
                       {"g": "G2,2 + u(1)^2", "subalgebras": [("G2,2",)]}]},
    "B12-00282/0,1": {"algebras": [{"g": "A2,1 + B3,1 + u(1)", "subalgebras": [("B3,1",)], "also": [("A2,1", "B3,1")]},
                       {"g": "A3,1 + A3,1", "subalgebras": [("A3,1",)]},
                       {"g": "A3,1 + G2,1 + u(1)", "subalgebras": [("A3,1",)], "also": [("A3,1", "G2,1")]}]},
}


def dimension(g):
    """dim of a reductive algebra written as in CASES: "A1,1^5 + u(1)", "C3,1 + u(1)^2", ..."""
    total = 0
    for term in g.split("+"):
        term = term.strip()
        name, _, power = term.partition("^")
        power = int(power) if power else 1
        total += power * (1 if name == "u(1)" else blocks.block(name).rd.dim)
    return total


def case(index):
    """The entry of CASES for a candidate number, checked against the candidate: every algebra has dimension n_1 and
    contains the subalgebras named for it."""
    from .. import data
    if index not in CASES:
        raise KeyError(f"candidate {index} is not in the list of the commutant residue test: {sorted(CASES, key=str)}")
    cand = data.candidate(index)
    for alg in CASES[index]["algebras"]:
        if dimension(alg["g"]) != cand["n_1"]:
            raise ValueError(f"candidate {index}: dim {alg['g']} != n_1 = {cand['n_1']}")
        ideals = []
        for term in alg["g"].split("+"):
            name, _, power = term.strip().partition("^")
            ideals += [name] * (int(power) if power else 1)
        for U in alg["subalgebras"] + alg.get("also", []):
            rest = list(ideals)
            for name in U:
                if name not in rest:
                    raise ValueError(f"candidate {index}: {' x '.join(U)} is not a product of ideals of {alg['g']}")
                rest.remove(name)
    return CASES[index]
