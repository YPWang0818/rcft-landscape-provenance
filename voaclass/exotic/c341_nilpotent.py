"""
No. 341: relations in the C_2-algebra of the even model B_0' (c = 17/10), exactly over Q (c-src/ffva/nilp_q).

    weight 12:  W^3 in C_2(B_0') + omega B_0' + Q B_0';
    weight 18:  omega^3 (W - a omega^2)^3 and (Q - b omega^3)^3 in C_2(B_0'),   a = -22725/244, b = 516425625/7442.

So a point of the C_2-variety with omega = 1 has W = a and Q = b, and one with omega = Q = 0 has W = 0.  Each relation is an identity
target = sum c_i s_(-k) x (s in {omega, W, Q}, k >= 2, x a word; in weight 12 also omega_(-1) x and Q_(-1) x) with rational c_i, compared on
every coordinate of the Fock space.  A prime selects independent words and nothing depends on that choice.

    compute(weight=18)     a few seconds for weight 12 alone, 2 min and 1.4 GB with weight 18
    python -m voaclass.exotic.c341_nilpotent [--weight 12|18] [--out FILE]
"""
import json
import sys
import time

DIMS = [0, 1, 1, 3, 3, 7, 8, 15, 19, 32, 41, 65, 85, 127, 168]                # words in weights 1 .. 15 = dim B_0'
RELATIONS = {"W3": (12, 65, 350), "X": (18, 444, 2741), "Y": (18, 444, 2741)}       # weight, independent elements, dimension of the Fock space
A, B = "-22725/244", "516425625/7442"


def compute(weight=18, p=2096221):
    from . import c341_ffva as ff
    t0 = time.time()
    out, _ = ff.run("nilp_q", [p] + ([12] if weight == 12 else []))
    rec = {"source": "computed", "a": A, "b": B, "selection_prime": p, "dims": [], "relations": {}}
    for line in out.splitlines():
        t = line.split()
        if t and t[0] == "dim":
            rec["dims"].append(int(t[2]))
        elif t and t[0] == "relation":
            rec["relations"][t[1]] = dict(zip(("weight", "elements", "coordinates", "nonzero_coefficients", "digits"), map(int, t[2:])))
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def check(r, names=("W3", "X", "Y")):
    assert (r["a"], r["b"]) == (A, B) and set(names) <= set(r["relations"]), "a relation is missing"
    for k in names:
        v = r["relations"][k]
        assert (v["weight"], v["elements"], v["coordinates"]) == RELATIONS[k] and 0 < v["nonzero_coefficients"] <= v["elements"], (k, v)
    assert r["dims"] == DIMS[:len(r["dims"])] and len(r["dims"]) == (15 if "X" in names else 10), r["dims"]
    return True


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--weight", type=int, choices=(12, 18), default=18)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = compute(a.weight)
    ok = check(r, ("W3",) if a.weight == 12 else ("W3", "X", "Y"))
    print(json.dumps(r))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
