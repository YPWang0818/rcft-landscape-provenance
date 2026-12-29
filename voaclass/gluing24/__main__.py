"""python -m voaclass.gluing24 [index ...]: one line per candidate (default: the vector this argument excludes, which stage A drops)."""
import sys

from . import DROPPED, verify


def main(argv):
    for index in ([int(x) if x.isdigit() else x for x in argv] or DROPPED):
        r = verify(index)
        d = r["details"]
        realized = ", ".join(f"({x['n_1']}; {x['a']}, {x['b']}) in {x['host']}" for x in d["realized"])
        print(f"candidate {index}: {'excluded' if r['excluded'] else 'NOT excluded'}  [{r['argument']}]  "
              f"(n_1; a, b) = ({d['n_1']}; {', '.join(map(str, d['rows']['leading_coefficients']))}); realized: {realized}; "
              f"J needs grade >= {d['weight_bound']['lowest_possible_grade']} outside the fermionic hosts  "
              f"({r['seconds']:.2f} s)")


if __name__ == "__main__":
    main(sys.argv[1:])
