"""Stage A, the input: the Atlas records of rank <= 12 (data/atlas/), read exactly (voaclass.stage_a.atlas, .cyclotomic)."""
import gzip
import hashlib
import json
import os
from fractions import Fraction as F

from flint import arb

from voaclass import data as paperdata
from voaclass.stage_a import atlas
from voaclass.stage_a.cyclotomic import Field, conductor


def test_source_files_are_the_download_members():
    src = json.load(open(os.path.join(atlas.ATLAS, "SOURCE.json")))
    assert [m["rank"] for m in src["members"]] == list(range(1, 13))
    for m in src["members"]:
        raw = gzip.open(os.path.join(atlas.ATLAS, m["file"])).read()
        assert len(raw) == m["bytes"] and hashlib.sha256(raw).hexdigest() == m["sha256"]
        assert len(json.loads(raw)["records"]) == m["records"]


def test_cyclotomic_parse_and_values():
    assert conductor(["-E(2/5) - E(3/5)", "1", "2*E(1/12)"]) == 60
    K = Field(5)
    phi = K.parse("-E(2/5) - E(3/5)")
    assert K.is_real(phi)
    assert K.mul(phi, phi) == K.parse("1") + phi                 # the golden ratio: phi^2 = 1 + phi
    v = K.to_acb(phi, 128)
    assert v.real.overlaps((1 + arb(5).sqrt()) / 2) and v.imag.overlaps(arb(0))
    L = Field(12)
    assert L.parse("1 + 2*E(1/12) - E(5/12)") == L.one + 2 * L.root(1) - L.root(5)
    assert L.conj(L.root(1)) == L.root(11)


def test_counts():
    sel = atlas.selection()
    assert sum(len(atlas.records(r)) for r in range(1, 13)) == 2795
    assert len(sel) == 614 and len({d.atlas_id for d in sel}) == 614
    win = [d for d in sel if d.in_window]
    assert len(win) == 542
    rest = [d for d in sel if not d.in_window]
    assert sum(d.rank == 1 for d in rest) == 1
    assert sum(d.rank >= 2 and d.c < 1 for d in rest) == 43 and sum(d.rank >= 2 and d.c == 1 for d in rest) == 28


def test_axioms_hold_exactly_for_every_selected_datum():
    for d in atlas.selection():
        assert atlas.check(d) == [], d.atlas_id


def test_reproduces_the_data_files():
    """data/modular_data_rank12.json and data/modular_data.json are functions of the Atlas records."""
    sel = {d.atlas_id: d for d in atlas.selection()}
    files = paperdata.all_data_rank12()
    assert sorted(sel) == sorted(e["atlas_id"] for e in files)
    for e in files:
        d = sel[e["atlas_id"]]
        assert d.rank == e["rank"] and d.c == F(e["c"]) and d.in_window == e["in_paper"]
        assert d.spins == [F(x) for x in e["spins"]]
        assert sorted(map(tuple, d.fusion)) == sorted(map(tuple, e["fusion"]))
        assert d.global_dimension_squared == e["global_dimension_squared"]
        dims = [d.F.to_acb(x, 128).real for x in d.S[0]]
        assert all(abs(float(x.mid()) - y) < 1e-9 for x, y in zip(dims, e["dimensions"]))
    for e in paperdata.all_data():
        d = sel[e["atlas_id"]]
        assert d.in_window and d.c == F(e["c"]) and d.spins == [F(x) for x in e["spins"]]
