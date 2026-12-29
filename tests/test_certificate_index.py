"""doc/certificates.md lists every record of the exotic candidates; INDEX.md is what scripts/make_index.py writes."""
import os
import re
import subprocess
import sys

from voaclass.exotic import stage

DOC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "doc", "certificates.md")


def _listed():
    """{candidate: set of records} of the table rows, and the rows marked "to be shipped" (a stage whose record is not shipped yet)."""
    listed, pending = {}, {}
    with open(DOC) as fh:
        for line in fh:
            m = re.match(r"\| ((?:`\d+`(?:, )?)+): ((?:`\w+`(?:, )?)+) \|", line)
            for n in re.findall(r"\d+", m[1]) if m else ():
                (pending if "to be shipped" in line else listed).setdefault(n, set()).update(re.findall(r"\w+", m[2]))
    return listed, pending


def test_pending_records_are_not_shipped_and_are_stages():
    """A row marked "to be shipped" names a heavy stage of the candidate that has no shipped record yet and is not in ORDER (once the
    record is shipped the row must lose the mark and the stage join verify())."""
    import importlib
    _, pending = _listed()
    assert pending == {}
    for n, names in pending.items():
        mod = importlib.import_module(f"voaclass.exotic.c{n}")
        for name in names:
            st = mod.STAGES[name]
            assert st.heavy and st.pending and not st.is_shipped() and name in mod.PENDING and name not in mod.ORDER


def test_every_record_is_listed():
    listed, _ = _listed()
    files = {n: {f[:-5] for f in os.listdir(os.path.join(stage.RECORDS, n)) if f.endswith(".json")}
             for n in os.listdir(stage.RECORDS) if n.isdigit()}
    assert set(listed) == set(files)
    for n, names in files.items():
        assert listed[n] == names, (n, listed[n] ^ names)


def test_index_is_current():
    root = os.path.dirname(os.path.dirname(DOC))
    assert subprocess.run([sys.executable, os.path.join(root, "scripts", "make_index.py"), "--check"], cwd=root).returncode == 0
