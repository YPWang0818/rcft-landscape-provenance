"""python -m voaclass.moments [index ...]: one line per candidate (default: the candidates of this family)."""
import sys

from .. import data
from . import CANDIDATES, verify


def main(argv):
    """Print `verify(index)` for the given candidate numbers: argument, verdict, seconds, and which argument removes which
    algebra."""
    indices = [int(x) if x.isdigit() else x for x in argv] or sorted(CANDIDATES, key=lambda n: (isinstance(n, str), str(n)))
    for i in indices:
        r = verify(i)
        d = r["details"]
        parts = [f"{a['algebra']}: {a['removed_by'] or 'left'}" for a in d["algebras"]]
        print(f"{data.label(i):<26s}  {r['argument']:17s} excluded={r['excluded']!s:5s} {r['seconds']:6.1f} s   " + "; ".join(parts), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
