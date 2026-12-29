"""
No. 341: the three vacuum series of the record `channels` recomputed (stage `vacuum`).

The record `channels` holds, besides the channel coefficients, the vacuum series of the crossing systems through weight 20 (21
coefficients each), from the original computation:

    V_b    = chi_{27/5} G_w^-1 chi_{27/5}        V_phi = chi_10 G_w^-1 chi_10        S0 = chi_10 G_w^-1 chi_{27/5}

(G_w the invariant form of B_0' on its weight-w space, chi_x the zero-mode functional on the top of the Fock module of weight x;
c-src/ffva/vacuum_q, exact over Q).  This stage computes them with vacuum_q through weight nv (full: 20; smoke: 12; nv = 18 was the
full run of 2026-12-27) and, for nv < 20, takes weight nv + 1 from the symmetry of a four-point vacuum series

    f(z) = f(z/(z-1)):   for odd n,   2 a_n = sum_{w < n} (-1)^w C(n-1, n-w) a_w,

(the coefficient of z^n in f(z/(z-1)) is sum_{1 <= w <= n} (-1)^w C(n-1, n-w) a_w); for even n the same identity is a relation among
the lower coefficients, checked on the computed ones.  Every coefficient 0 .. min(nv + 1, 20) is compared with the record
`channels`.  At nv = 20 all 21 coefficients of the record are computed (no derived one); at nv <= 18 weight 20 is not
recomputed (field "weight20").

    compute(nv=20)              about 7 GB per series at nv = 20 (the original computation); 3.3 min and 2.4 GB per series at
                                nv = 18; 2-3 s each at nv = 12
    check(r)                    counts, the symmetry, the derived coefficient, agreement with the shipped record `channels`
    compare(smoke, record)      a smoke run equals the shipped record of this stage on its weights
"""
import hashlib
import json
from fractions import Fraction as F
from math import comb

SERIES = {"V_b": ("27/5", "27/5"), "V_phi": ("10", "10"), "S0": ("10", "27/5")}
LENGTH = 21                                  # coefficients of each series in the record channels (weights 0 .. 20)
P = 2096221                                  # selects independent words only; the arithmetic is exact over Q
WEIGHT20 = ("from the original computation: not recomputed here (vacuum_q at NV = 20 needs about 7 GB per series; "
            "to be run on a larger machine)")
WEIGHT20_DONE = "computed here (nv = 20)"


def _layout(nv):
    """The weights of a record at nv: computed 0..nv, derived nv + 1 (only below the end of the record), unchecked the rest."""
    if nv % 2 or not 2 <= nv <= LENGTH - 1:
        raise ValueError("nv must be even, 2 <= nv <= 20")
    derived = [nv + 1] if nv + 1 < LENGTH else []
    checked = list(range(nv + 1)) + derived
    return {"computed": list(range(nv + 1)), "derived": derived, "checked": checked, "unchecked": list(range(len(checked), LENGTH)),
            "weight20": WEIGHT20_DONE if nv == LENGTH - 1 else WEIGHT20}


def odd_from_lower(a, n):
    """The coefficient a_n (n odd) forced by f(z) = f(z/(z-1)) from a_0 .. a_{n-1}."""
    assert n % 2 == 1 and len(a) >= n
    return sum((-1) ** w * comb(n - 1, n - w) * F(a[w]) for w in range(1, n)) / 2


def symmetric_through(a, n):
    """True when a_0 .. a_n satisfy the identities of f(z) = f(z/(z-1)) for every weight m <= n (odd m: a_m is the forced value;
    even m: the relation among the lower coefficients holds)."""
    a = [F(x) for x in a]
    for m in range(1, n + 1):
        s = sum((-1) ** w * comb(m - 1, m - w) * a[w] for w in range(1, m))
        if (m % 2 and 2 * a[m] != s) or (m % 2 == 0 and s != 0):
            return False
    return True


def channels_vacuum():
    from . import c341
    return c341.STAGES["channels"].shipped()["vacuum"]


def _digest(vac):
    return hashlib.sha256(json.dumps({k: vac[k] for k in SERIES}, sort_keys=True).encode()).hexdigest()


def one(name, nv, p=P):
    """vacuum_q nv p x1 x2 for one series: its coefficients 0 .. nv, the dimensions of B_0', strong generation, time and memory."""
    from . import c341_ffva as ff
    x1, x2 = SERIES[name]
    r = ff.vacuum(nv, p, x1, x2, measure=True)
    return {"x1": x1, "x2": x2, "computed": [r["series"][str(w)] for w in range(nv + 1)], "dims": r["dims"],
            "strong_generation": r["strong_generation"], "seconds": r["seconds"], "peak_mb": r["peak_mb"]}


def compute(params):
    """The record of the stage: the three series through weight nv (one work unit each), weight nv + 1 from the symmetry, and the
    comparison with the record `channels`."""
    from . import stage
    nv = params.get("nv", 20)
    lay = _layout(nv)
    vac = channels_vacuum()
    rec = {"source": "computed", "nv": nv, "selection_prime": P, "series": {}, "derived": {}, "symmetric": {}, "agree": {}}
    for name in SERIES:
        s = stage.unit(name, lambda name=name: one(name, nv))
        rec["series"][name] = s
        a = s["computed"]
        rec["symmetric"][name] = symmetric_through(a, nv)
        rec["derived"][name] = {str(w): str(odd_from_lower(a, w)) for w in lay["derived"]}
        mine = [F(x) for x in a] + [odd_from_lower(a, w) for w in lay["derived"]]
        rec["agree"][name] = mine == [F(x) for x in vac[name][:len(lay["checked"])]]
    rec["record_length"] = LENGTH
    rec["checked_weights"] = lay["checked"]
    rec["computed_weights"] = lay["computed"]
    rec["derived_weights"] = lay["derived"]
    rec["unchecked_weights"] = lay["unchecked"]
    rec["checked"] = f"{len(lay['checked'])} of {LENGTH} coefficients of each series"
    rec["weight20"] = lay["weight20"]
    rec["channels_vacuum_sha256"] = _digest(vac)
    rec["all_agree"] = all(rec["agree"].values()) and all(rec["symmetric"].values())
    rec["seconds"] = round(sum(s["seconds"] for s in rec["series"].values()), 1)     # the three runs (also when resumed from units)
    rec["peak_mb"] = max(s["peak_mb"] for s in rec["series"].values())
    return rec


def check(r, vac=None):
    """Counts, the symmetry of the computed coefficients, the derived coefficient recomputed, every coefficient 0 .. nv + 1 equal to
    the record `channels` (vac: its "vacuum"; default the shipped one), and the flags of the record equal to the recomputed ones."""
    from . import c341
    vac = channels_vacuum() if vac is None else vac
    nv = r["nv"]
    lay = _layout(nv)
    assert set(r["series"]) == set(SERIES) == set(r["derived"]) == set(r["agree"]) == set(r["symmetric"])
    assert all(len(vac[k]) == LENGTH for k in SERIES), "the record channels has not 21 coefficients per series"
    assert r["checked_weights"] == lay["checked"] and r["computed_weights"] == lay["computed"]
    assert r["derived_weights"] == lay["derived"] and r["unchecked_weights"] == lay["unchecked"]
    assert r["record_length"] == LENGTH and r["weight20"] == lay["weight20"]
    assert r["checked"] == f"{len(lay['checked'])} of {LENGTH} coefficients of each series"
    for name, (x1, x2) in SERIES.items():
        s = r["series"][name]
        assert (s["x1"], s["x2"]) == (x1, x2), name
        a = s["computed"]
        assert len(a) == nv + 1 and F(a[0]) == 1, name
        assert s["dims"] == c341.VAC_DIMS[:nv + 1] and s["strong_generation"] is True, name
        sym = symmetric_through(a, nv)
        d = [odd_from_lower(a, w) for w in lay["derived"]]
        assert r["derived"][name] == {str(w): str(x) for w, x in zip(lay["derived"], d)}, name
        agree = [F(x) for x in a] + d == [F(x) for x in vac[name][:len(lay["checked"])]]
        assert sym and agree, f"{name}: the computed series differs from the record channels"
        assert r["symmetric"][name] is True and r["agree"][name] is True, name
    assert r["all_agree"] is True
    assert r["channels_vacuum_sha256"] == _digest(vac), "the record channels has changed"
    return True


def compare(smoke, rec):
    """A smoke run (nv = 12) checked by itself and equal, coefficient by coefficient, to the shipped record of this stage."""
    check(smoke)
    for name in SERIES:
        a = smoke["series"][name]["computed"]
        full = rec["series"][name]["computed"] + [rec["derived"][name][str(w)] for w in rec["derived_weights"]]
        assert [F(x) for x in a] == [F(x) for x in full[:len(a)]], name
        assert F(smoke["derived"][name][str(smoke["nv"] + 1)]) == F(full[smoke["nv"] + 1]), name
    return True


def plan(params):
    nv = params.get("nv", 20)
    return {"units": [{"key": name, "size": nv} for name in SERIES], "exponent": 0, "size_label": "weight",
            "note": f"three runs of vacuum_q at NV = {nv}, one after another (NV = 18: about 3.3 min and 2.4 GB each; NV = 20: about 7 GB each)"}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nv", type=int, default=12)
    args = ap.parse_args()
    res = compute({"nv": args.nv})
    print(json.dumps({k: v for k, v in res.items() if k != "series"}, indent=1))
    print({k: (v["seconds"], v["peak_mb"]) for k, v in res["series"].items()})
    print("check:", check(res))
