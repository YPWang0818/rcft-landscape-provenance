"""Complete anisotropy (voaclass.exotic.condensable): the data of Nos. 341, 359 and 360 have no condensable algebra but the unit,
since S b_A has an entry with negative real part for every candidate algebra A; the controls B10-00224 and B12-00281, which have
a condensable algebra, keep one."""
import copy

import pytest

from voaclass.exotic import c341, c359, c360, condensable, stage


@pytest.mark.parametrize("atlas_id, tested, margin", [("B11-00120", 3, 0.198), ("B12-00057", 14, 0.047), ("B12-00061", 14, 0.047)])
def test_anisotropic(atlas_id, tested, margin):
    r = condensable.anisotropy(atlas_id)
    assert r["anisotropic"] and r["tested"] == r["refuted"] == tested and not r["not_refuted"]
    assert margin < r["margin"] < margin + 0.002


def test_controls_keep_a_condensable_algebra():
    """B10-00224 (No. 297): 1 + N with dim C_A^loc = 7 is kept; B12-00281 (No. 399): 1 + X_7 (the lattice extension) is kept, with
    three further vectors (the test is necessary only)."""
    c = condensable.controls()
    a = c["B10-00224"]
    assert not a["anisotropic"] and [x["multiplicities"] for x in a["not_refuted"]] == [{"6": 1}]
    b = c["B12-00281"]
    assert not b["anisotropic"] and {"7": 1, "8": 0} in [x["multiplicities"] for x in b["not_refuted"]] and len(b["not_refuted"]) == 4


@pytest.mark.parametrize("mod, atlas_id", [(c341, "B11-00120"), (c359, "B12-00057"), (c360, "B12-00061")])
def test_stage_and_statement(mod, atlas_id):
    rec = stage.run(mod.STAGES["anisotropy"], "mock", log=None)
    assert condensable.check(rec, atlas_id)
    st = condensable.statement(rec, atlas_id, "sec:ex-cat-data (anisotropic)")
    assert st["ok"] and st["value"]["refuted"] == st["value"]["tested"]
    bad = copy.deepcopy(rec)
    bad["controls"]["B10-00224"]["not_refuted"] = []                 # a control that keeps nothing: the test would be too strong
    assert not condensable.check(bad, atlas_id)
    bad = copy.deepcopy(rec)
    bad["candidate"]["anisotropic"] = False
    assert not condensable.check(bad, atlas_id)
    assert not condensable.check(rec, "B12-00281")
