"""The candidate numbers are the paper's (1..596): its Table 2 (the exotic VOAs), and its Table 3 (the ten excluded candidates)."""
import json
import os

from voaclass import data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE2 = {297: ("B10-00224", "6"), 298: ("B10-00224", "6"), 163: ("B08-00283", "8"), 399: ("B12-00281", "8"),
          400: ("B12-00281", "8"), 401: ("B12-00282", "8"), 269: ("B10-00112", "8"), 333: ("B11-00075", "5"),
          366: ("B12-00071", "8"), 341: ("B11-00120", "32/5"), 359: ("B12-00057", "8"), 360: ("B12-00061", "8")}
TABLE3 = {196: "B09-00082", 199: "B09-00082", 220: "B09-00150", 367: "B12-00071", 373: "B12-00101", 393: "B12-00200",
          395: "B12-00200", 397: "B12-00200", 402: "B12-00282", 489: "B12-00772"}


def test_numbers_1_to_596():
    assert [c["index"] for c in data.candidates()] == list(range(1, 597))
    assert len(data.removed()) == 17 and all("key" in v and "index" not in v for v in data.removed())


def test_paper_tables():
    for n, (atlas, c) in TABLE2.items():
        assert (data.candidate(n)["atlas_id"], data.candidate(n)["c"]) == (atlas, c), n
    excl = json.load(open(os.path.join(ROOT, "data", "exclusions.json")))["excluded"]
    assert sorted(int(k) for k in excl if k.isdigit()) == sorted(TABLE3)
    for n, atlas in TABLE3.items():
        assert data.candidate(n)["atlas_id"] == atlas, n

