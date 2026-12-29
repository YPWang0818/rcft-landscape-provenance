"""python -m voaclass.lattices [index ...]: one line per candidate (default: every candidate of the kinds of this
package): the vertex operator algebra of its specification is built and compared on 16 coefficients."""
import sys

from .. import identify
from . import KINDS


def candidates():
    """The numbers of the candidates whose specification is of one of the KINDS."""
    return [e["index"] for e in identify.identifications() if e["kind"] in KINDS]


def describe(spec):
    """A one-line name of a specification."""
    kind = spec["kind"]
    if kind == "e8_s3":
        return f"V_E8^S3, classes ({spec['sigma']}, {spec['tau']})"
    rank = len(spec["gram"])
    return {"vl_plus": f"V_L^+, L of rank {rank}",
            "lattice_orbifold": f"V_L^g, L of rank {rank}, g a lifted involution",
            "lattice_s3": f"V_L^S3, L of rank {rank}"}[kind]


def main(argv):
    """Verify the candidates named in argv (all of this package when empty); exit status 0 when all agree."""
    ok = True
    for index in ([int(a) for a in argv] or candidates()):
        res = identify.verify(index, 16)
        ok &= res["identified"]
        spec = identify.identification(index)["spec"]
        print(f"candidate {index}: {describe(spec)}: {res['modules']} modules, "
              f"{'identified' if res['identified'] else 'NOT identified'} on {res['coefficients']} coefficients; "
              f"{res['seconds']} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
