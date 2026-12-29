"""The 22 exclusions from the current algebras left by stage A (voaclass.exclusions)."""
import ast
import pathlib

import pytest

from voaclass import data, exclusions as X


def test_the_exclusions_import_no_route_tables():
    root = pathlib.Path(X.__file__).parent
    seen, todo = set(), ["exclusions.py", "stage_a/exclude.py", "stage_a/weightone.py", "moments/certified.py", "moments/fourth.py",
                         "moments/tables.py", "moments/dimension.py", "residue/certified.py", "residue/representation.py",
                         "residue/principal.py", "residue/blocks.py", "vvmf/certify.py"]
    for name in todo:
        for node in ast.walk(ast.parse((root / name).read_text())):
            if isinstance(node, ast.ImportFrom):
                seen.add(node.module or "")
                seen |= {a.name for a in node.names}
    assert not {m for m in seen if m == "routes"}


def test_left_is_read_from_stage_a():
    assert X.left(196) == [([], 7)] and X.left("B09-00082/3,4") == [([("G2", 4)], 0)]
    assert len(X.left(367)) == 15 and all(X.left(n) for n in X.ARGUMENTS)
    # every algebra left has dimension n_1, and every subalgebra tested occurs
    for n in X.ARGUMENTS:
        for ideals, r in X.left(n):
            assert sum(X._root_data(a).dim for a, _ in ideals) + r == data.candidate(n)["n_1"]
        for u in X.RESIDUE.get(n, []) + X.FOURTH_RESIDUE.get(n, []):
            assert any(X._contains(ideals, u) for ideals, _ in X.left(n))


@pytest.mark.parametrize("n", [196, "B09-00082/3,4", "B12-01183/1,2,0,0", 489])
def test_quick_arguments(n):
    assert X.verify(n)["excluded"]


def test_details():
    assert X.verify("B09-00082/3,4")["details"]["algebras"][0]["refutation"] == ("lowest space", 1)
    assert X.verify("B12-01183/1,2,0,0")["details"]["algebras"][0]["refutation"] == ("combination", 1, -16, 1)


def test_branching_does_not_refute_an_affine_algebra():
    """Control: the characters of an affine VOA branch into its own modules."""
    c = next(c for c in data.candidates() if c["known_theory"] == "(F4)_1")
    assert X.branching_refutation(c, [("F4", 1)]) is None


@pytest.mark.parametrize("n", ["B08-00290/0,1,2", 199, 220])
def test_residue(n):
    r = X.verify(n)
    assert r["excluded"] and all(r["details"]["algebras"].values())


@pytest.mark.slow
@pytest.mark.parametrize("n", sorted(set(X.ARGUMENTS) - {196, "B09-00082/3,4", "B12-01183/1,2,0,0", 489, "B08-00290/0,1,2", 199, 220}, key=str))
def test_the_other_exclusions(n):
    assert X.verify(n)["excluded"]


@pytest.mark.parametrize("key", sorted(X.SURVIVORS))
def test_the_four_further_vectors_are_excluded(key):
    assert X.verify(key)["excluded"]
