"""Put a generated table into the paper.

The paper is paper/main.tex and the section files it \\input's (paper/sections/*.tex); each generated table sits, in
one of these files, between the lines

    % BEGIN GENERATED <name>
    % END GENERATED <name>

and splice(name, text) replaces what lies between them (the marker lines are kept).
"""
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
MAIN = os.path.join(PAPER, "main.tex")


def sources():
    """The .tex files of the paper: main.tex and the section files."""
    return [MAIN] + sorted(glob.glob(os.path.join(PAPER, "sections", "*.tex")))


def splice(name, text):
    """Replace the block `name` of the paper by `text`; return the path of the file that holds it."""
    begin, end = f"% BEGIN GENERATED {name}\n", f"% END GENERATED {name}"
    found = []
    for path in sources():
        with open(path) as f:
            doc = f.read()
        if begin in doc or end in doc:
            found.append((path, doc))
    if len(found) != 1:
        raise ValueError(f"block '{name}': expected in exactly one file of the paper, found in {[p for p, _ in found]}")
    path, doc = found[0]
    if doc.count(begin) != 1 or doc.count(end) != 1:
        raise ValueError(f"{path}: expected one block '{name}' between its BEGIN and END GENERATED lines")
    i = doc.index(begin) + len(begin)
    j = doc.index(end)
    if j < i:
        raise ValueError(f"{path}: block '{name}' ends before it begins")
    with open(path, "w") as f:
        f.write(doc[:i] + text.rstrip("\n") + "\n" + doc[j:])
    return path
