"""The end-to-end command `python -m voaclass` on two quick candidates, and the registry of excluded candidates."""
import json

import pytest

from voaclass import __main__ as e2e
from voaclass import data
from voaclass.vvmf import engine


def test_registry_covers_the_22_excluded_candidates():
    from voaclass import exclusions
    nums = sorted(n for n in exclusions.ARGUMENTS if isinstance(n, int))
    keys = sorted(n for n in exclusions.ARGUMENTS if isinstance(n, str))
    assert nums == [196, 199, 220, 367, 373, 393, 395, 397, 402, 489]          # the ten of the paper's Table 3
    assert len(keys) == 12                                                      # the twelve that stage B also excludes
    assert sorted(map(str, exclusions.ARGUMENTS)) == sorted(data._load("exclusions.json")["excluded"])
    # the four vectors that no weight-one test of stage A excludes
    dropped = data._load("stage_a/dropped.json")["vectors"]
    assert sorted(v["key"] for v in dropped if v["test"] is None) == sorted(exclusions.SURVIVORS)
    # the two vectors that stage A drops and the gluing arguments exclude independently are not candidates
    assert [key for _, key, _ in e2e.DROPPED] == ["B12-00579/1,1,1", "B10-00303/0,1,2"]
    assert all(data.candidate(key)["index"] == key for _, key, _ in e2e.DROPPED)


@pytest.mark.skipif(not engine.available(), reason="c-src/vvmf is not built (make -C c-src/vvmf)")
def test_command_on_two_candidates(tmp_path, capsys):
    out = tmp_path / "result.json"
    assert e2e.main(["220", "B09-00082/3,4", "--json", str(out)]) == 0
    assert "2 of 2 exclusions confirmed, 1 of 1 second arguments" in capsys.readouterr().out
    doc = json.load(open(out))
    assert doc["confirmed"] and [r["candidate"] for r in doc["results"] if r["role"] == "exclusion"] == [220, "B09-00082/3,4"]
