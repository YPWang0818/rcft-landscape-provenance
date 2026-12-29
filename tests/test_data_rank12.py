"""data/modular_data_rank12.json: the 614 modular data of rank <= 12 with positive quantum dimensions (voaclass.data)."""
from fractions import Fraction as F

from voaclass import data


def test_counts():
    allr = data.all_data_rank12()
    assert len(allr) == 614 and len({d["atlas_id"] for d in allr}) == 614
    paper = [d for d in allr if d["in_paper"]]
    assert len(paper) == 542
    assert sum(d["rank"] == 1 for d in allr) == 1
    low = [d for d in allr if d["rank"] >= 2 and F(d["c"]) <= 1]
    assert len(low) == 71 and sum(F(d["c"]) < 1 for d in low) == 43
    assert all((d["rank"] >= 2 and 1 < F(d["c"]) <= 8) == d["in_paper"] for d in allr)


def test_agrees_with_the_542():
    by = {d["atlas_id"]: d for d in data.all_data_rank12()}
    for d in data.all_data():
        e = by[d["atlas_id"]]
        assert e["in_paper"] and int(e["rank"]) == int(d["rank"]) and F(e["c"]) == F(d["c"])
        assert [F(x) for x in e["spins"]] == [F(x) for x in d["spins"]]
        assert sorted(map(tuple, e["fusion"])) == sorted(map(tuple, d["fusion"]))


def test_global_dimension_hits():
    from flint import arb
    D2 = arb(1287) / 2 + arb(351) / 2 * arb(13).sqrt()
    hits = sorted(d["atlas_id"] for d, _ in data.global_dimension_hits(D2, 128))
    assert hits == ["B12-00071", "B12-00281", "B12-00282"]
    d = data.datum_rank12("B01-00000")
    assert d["rank"] == 1 and F(d["c"]) == 8 and not d["in_paper"]
