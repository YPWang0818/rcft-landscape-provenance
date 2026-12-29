"""Work units of the full mode (voaclass.exotic.stage): checkpoints, resumption after a crash, the codec, pass-through in mock and
smoke mode, and resumed runs of real heavy stages (with reduced parameters) that reproduce the uninterrupted record."""
import json
import math
import os
from fractions import Fraction

import numpy as np
import pytest

from voaclass.exotic import stage


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "LOGS", str(tmp_path / "logs"))
    return tmp_path


@pytest.fixture
def records(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "RECORDS", str(tmp_path / "records"))
    return tmp_path


def _strip(x, drop=("seconds",)):
    """A record without its timings (they differ between runs)."""
    if isinstance(x, dict):
        return {k: _strip(v, drop) for k, v in x.items() if k not in drop}
    if isinstance(x, list):
        return [_strip(v, drop) for v in x]
    return x


# ------------------------------------------------------------------------------------------------ a toy heavy stage
class Crash(Exception):
    pass


def toy_stage(calls, crash_after=None, name="toy"):
    """Units u0 .. u{n-1}: independent units (values with arrays, tuples, Fractions, int keys) and a chain (s0, s1, ...) carrying a
    random generator and an array from unit to unit, as the stateful loops of the real stages do."""
    def compute(params):
        U = stage.units()
        done = [0]

        def tick():
            done[0] += 1
            if crash_after is not None and done[0] > crash_after:
                raise Crash()
        rec = {"independent": [], "chain": []}
        for i in range(params["n"]):
            def one(i=i):
                calls.append(f"u{i}")
                return {"i": i, "sq": np.arange(i + 3, dtype=np.uint64) ** 2, "big": np.array([2 ** 40 + i], dtype=np.int64),
                        "t": (i, "x"), "q": Fraction(i, 7), "k": {i: [i, i + 1]}, "f": np.float64(i) / 3}
            tick() if not U.done(f"u{i}") else None
            v = stage.unit(f"u{i}", one)
            rec["independent"].append({"i": v["i"], "sq": v["sq"].tolist(), "dtype": str(v["sq"].dtype), "big": int(v["big"][0]),
                                       "t": list(v["t"]), "q": str(v["q"]), "k": {str(a): b for a, b in v["k"].items()},
                                       "f": float(v["f"])})
        rng = np.random.default_rng(5)
        acc = np.zeros(4, dtype=np.int64)
        for j in range(params["n"]):
            key = f"s{j}"
            if U.done(key):
                st = U.load(key)
                acc, rng.bit_generator.state = st["acc"], st["rng"]
                rec["chain"].append(st["out"])
                continue
            tick()
            calls.append(key)
            acc = acc + rng.integers(0, 1000, size=4)
            out = {"j": j, "acc": acc.tolist()}
            rec["chain"].append(out)
            U.save(key, {"acc": acc, "rng": rng.bit_generator.state, "out": out})
        return rec
    return stage.Stage(999, name, compute, full={"n": 5}, smoke={"n": 2}, heavy=True,
                       plan=lambda prm: {"units": [{"key": f"u{i}", "size": i + 1} for i in range(prm["n"])]
                                         + [{"key": f"s{j}"} for j in range(prm["n"])], "exponent": 1})


def test_codec_roundtrip():
    v = {"a": np.arange(6, dtype=np.uint64).reshape(2, 3), "b": np.array([-1, 2 ** 40], dtype=np.int64),
         "c": [(1, 2), (), Fraction(-3, 4)], 3: {"__x": 1}, (1, 2): np.int64(5), "e": np.float64(0.1), "f": True, "g": None,
         "h": np.zeros((0, 7), dtype=np.uint64), "i": np.array([0.5, 1e300]), "j": 2 ** 100, "k": float("inf")}
    s, arrays = stage.encode(v)
    json.dumps(s)
    w = stage.decode(json.loads(json.dumps(s)), arrays)
    assert set(w) == set(v)
    for k in v:
        if isinstance(v[k], np.ndarray):
            assert w[k].dtype == v[k].dtype and w[k].shape == v[k].shape and np.array_equal(w[k], v[k])
        else:
            assert w[k] == v[k] and type(w[k]) is type(v[k])
    assert {str(a.dtype) for a in arrays.values()} == {"uint32", "int64", "float64"}   # small non-negative integers: uint32
    with pytest.raises(TypeError):
        stage.encode({"x": {1, 2}})


def test_units_files_and_atomicity(logs):
    U = stage.Units(str(logs / "u"))
    assert U.active and not U.done("a")
    assert U("a", lambda: {"x": np.ones(3, dtype=np.uint64)})["x"].sum() == 3
    assert U.done("a") and U.keys() == ["a"] and U.computed == ["a"]
    assert U("a", lambda: 1 / 0)["x"].dtype == np.uint64 and U.reused == ["a"]
    assert not [f for f in os.listdir(logs / "u") if ".tmp" in f]
    with open(U.path("b"), "w") as f:                                   # a truncated checkpoint is recomputed
        f.write('{"key": "b", "value": ')
    assert U("b", lambda: 7) == 7 and U("b", lambda: 8) == 7
    with open(U.path("a", ".npz"), "r+b") as f:                         # so is one whose arrays are truncated
        f.truncate(10)
    assert U("a", lambda: {"x": np.zeros(2, dtype=np.uint64)})["x"].sum() == 0
    P = stage.Units()                                                   # pass-through
    assert not P.active and P("a", lambda: 3) == 3 and not P.done("a")
    P.save("a", 1)
    assert stage.units().active is False and stage.unit("k", lambda: 4) == 4


@pytest.mark.parametrize("k", [0, 2, 5, 7])
def test_interrupted_and_resumed(logs, monkeypatch, k):
    ref_calls = []
    monkeypatch.setattr(stage, "LOGS", str(logs / "ref"))
    ref = stage.run(toy_stage(ref_calls), "full", log=None)
    assert len(ref_calls) == 10
    monkeypatch.setattr(stage, "LOGS", str(logs / "run"))
    calls = []
    with pytest.raises(Crash):
        stage.run(toy_stage(calls, crash_after=k), "full", log=None)
    st = toy_stage([])
    assert not os.path.exists(st.result_path())
    assert len(stage.Units(st.unit_dir()).keys()) == k
    p = stage.plan(st)
    assert sum(r["done"] for r in p["units"]) == k and not p["done"]
    assert (p["estimate_seconds"] is not None) == (k > 0)
    calls2 = []
    rec = stage.run(toy_stage(calls2), "full", log=None)
    assert calls2 == ref_calls[k:]                                       # only the remaining units are computed
    assert rec == ref
    assert json.load(open(st.result_path())) == ref
    calls3 = []
    assert stage.run(toy_stage(calls3), "full", log=None) == ref and calls3 == []   # the stage result itself is reused
    assert stage.plan(st)["done"]


def test_mock_and_smoke_unaffected(logs, records):
    st = toy_stage([])
    os.makedirs(os.path.join(stage.RECORDS, "999"))
    with open(os.path.join(stage.RECORDS, "999", "toy.json"), "w") as f:
        json.dump({"shipped": True}, f)
    calls = []
    assert stage.run(toy_stage(calls), "mock", log=None) == {"shipped": True} and calls == []
    rec = stage.run(toy_stage(calls), "smoke", log=None)
    assert len(rec["independent"]) == 2 and calls == ["u0", "u1", "s0", "s1"]
    rec2 = stage.run(toy_stage(calls), "smoke", log=None)
    assert rec2 == rec and len(calls) == 8                               # smoke runs are never cached
    assert not os.path.exists(stage.LOGS)
    light = stage.Stage(999, "light", lambda prm: {"v": stage.unit("x", lambda: 2)})
    assert stage.run(light, "full", log=None) == {"v": 2} and not os.path.exists(stage.LOGS)


def test_promote(logs, records):
    checked = []

    def check(r):
        checked.append(r)
        if r.get("bad"):
            raise AssertionError("bad")
    st = toy_stage([])
    st.check = check
    with pytest.raises(FileNotFoundError):
        stage.promote(st)
    ref = stage.run(st, "full", log=None)
    os.makedirs(os.path.join(stage.RECORDS, "999"))
    with open(os.path.join(stage.RECORDS, "999", "toy.json"), "w") as f:
        json.dump({"old": 1}, f)
    path = stage.promote(st)
    stamped = dict(ref, code_commit=stage.code_commit())                  # the shipped record names the commit of the code
    in_git = os.path.isdir(os.path.join(stage.ROOT, ".git"))                     # outside a git checkout the stamp is None
    assert json.load(open(path)) == stamped and checked == [stamped] and bool(stamped["code_commit"]) == in_git
    assert json.load(open(os.path.join(stage.RECORDS, "999", "previous", "toy.json"))) == {"old": 1}
    assert stage.run(st, "mock", log=None) == stamped
    stage.write_json(st.result_path(), {"bad": True})
    with pytest.raises(AssertionError):
        stage.promote(st)
    stage.promote(st, force=True)
    assert json.load(open(os.path.join(stage.RECORDS, "999", "previous", "toy.json"))) == {"old": 1}   # the first previous stays


def test_nested_runs_and_groups(logs):
    """A stage run inside another restores the outer stage's units; a group is a sibling directory shared by stages."""
    inner = stage.Stage(999, "inner", lambda prm: {"v": stage.unit("i", lambda: 1, group="g")}, heavy=True)

    def outer_compute(prm):
        a = stage.unit("before", lambda: 1)
        r = stage.run(inner, "full", log=None)
        b = stage.unit("after", lambda: 2)
        return {"a": a, "b": b, "r": r}
    outer = stage.Stage(999, "outer", outer_compute, heavy=True)
    assert stage.run(outer, "full", log=None) == {"a": 1, "b": 2, "r": {"v": 1}}
    assert stage.Units(outer.unit_dir()).keys() == ["after", "before"]
    assert stage.Units(os.path.join(stage.LOGS, "999", "g")).keys() == ["i"]
    assert stage._ACTIVE == []


def test_cli_plan_lists_heavy_stages(capsys):
    from voaclass.exotic.__main__ import main
    assert main(["333", "--mode", "full", "--plan"]) == 0
    out = capsys.readouterr().out
    assert "[333] certificate" in out and "4 primes x 4 ideals" in out


# ------------------------------------------------------------------------------------------------ real stages, reduced parameters
def _resume_identical(st_full, units_to_drop, extra_clear=()):
    """Run a heavy stage in full mode, delete its result and the given units (a crash after the others), rerun, compare."""
    for f in extra_clear:
        f()
    ref = stage.run(st_full, "full", log=None)
    os.remove(st_full.result_path())
    U = stage.Units(st_full.unit_dir())
    dropped = 0
    for d in [U.dir] + [os.path.join(os.path.dirname(U.dir), g) for g in os.listdir(os.path.dirname(U.dir))
                         if os.path.isdir(os.path.join(os.path.dirname(U.dir), g))]:
        for key in stage.Units(d).keys():
            if any(key == k or key.startswith(k + "_") for k in units_to_drop):
                os.remove(os.path.join(d, key + ".json"))
                if os.path.exists(os.path.join(d, key + ".npz")):
                    os.remove(os.path.join(d, key + ".npz"))
                dropped += 1
    assert dropped >= len(units_to_drop)
    for f in extra_clear:
        f()
    rec = stage.run(st_full, "full", log=None)
    assert _strip(rec) == _strip(ref)
    return ref


def _as_full(mod, name, params=None):
    st = mod.STAGES[name]
    return stage.Stage(st.candidate, name, st.compute, full=params or st.smoke, heavy=True)


def test_resume_413_singular_blocks(logs):
    from voaclass.exotic import c401
    st = _as_full(c401, "singular")
    ref = _resume_identical(st, ["sector0", "sector2", "k0_L3_J6", "k0_L4_J8", "k2_L1_J22"])
    c401.STAGES["singular"].compare(ref, c401.STAGES["singular"].shipped())


def test_resume_zhu_steps(logs):
    """The three checkpointed steps of the Zhu algebra (on the toy L_1(sl2) of the smoke run)."""
    from voaclass.exotic import c163, zhu
    real = zhu.zhu
    try:
        zhu.zhu = lambda *a, **k: real(*a, **k, units=stage.units())
        st = stage.Stage(163, "zhu_toy", lambda prm: _plain_zhu(c163._toy_zhu()), heavy=True)
        _resume_identical(st, ["standard", "rewriting"])
        _resume_identical(st, ["rewriting"])
    finally:
        zhu.zhu = real


def _plain_zhu(rec):
    return json.loads(json.dumps(rec, default=str))


@pytest.mark.slow
def test_resume_163_coset_stages(logs):
    from voaclass.exotic import c163
    ref = _resume_identical(_as_full(c163, "coset_dims"), ["RW7", "RW8", "QP6", "QP7", "QP8"])
    c163.STAGES["coset_dims"].compare(ref, c163.STAGES["coset_dims"].shipped())
    ref = _resume_identical(_as_full(c163, "coset_strong"), ["S7_u5", "S8_u5", "S9_u5", "W9"])
    c163.STAGES["coset_strong"].compare(ref, c163.STAGES["coset_strong"].shipped())
    ref = _resume_identical(_as_full(c163, "coset_ring", {"nmax": 9, "qmax": 11}), ["R8", "R9", "Q11"])
    c163.STAGES["coset_ring"].compare(ref, c163.STAGES["coset_ring"].shipped())


@pytest.mark.slow
def test_resume_272_coset_bounds_and_certificate(logs):
    from voaclass.exotic import c269
    ref = _resume_identical(_as_full(c269, "coset_lower"), ["W5", "W6"])
    c269.STAGES["coset_lower"].compare(ref, c269.STAGES["coset_lower"].shipped())
    ref = _resume_identical(_as_full(c269, "coset_upper"), ["QP6", "QP7"])
    c269.STAGES["coset_upper"].compare(ref, c269.STAGES["coset_upper"].shipped())
    _resume_identical(_as_full(c269, "certificate", {"wmax": 3, "primes": 2, "ideals": 1}), ["p4611686018427387709"],
                      extra_clear=[c269._engine_runs.cache_clear])


@pytest.mark.slow
def test_resume_336_certificate(logs):
    from voaclass.exotic import c333
    st = _as_full(c333, "certificate", {"wmax": 3, "primes": 3, "ideals": 1})
    ref = _resume_identical(st, ["p4611686018427387701"])
    assert len(ref["runs"]) == 3 and all(r["failures"] == 0 for r in ref["runs"])


@pytest.mark.slow
def test_resume_principal_and_glued_certificates(logs):
    from voaclass.exotic import c399, c401
    ref = _resume_identical(_as_full(c401, "certificate", {"wmax": 3, "primes": 2, "ideals": 1, "next": False}),
                            ["p4611686018427387817"])
    assert len(ref["runs"]) == 2
    st = _as_full(c399, "certificate")
    ref = _resume_identical(st, ["p0_complement"])
    c399.STAGES["certificate"].compare(ref, c399.STAGES["certificate"].shipped())


@pytest.mark.slow
def test_resume_272_c2ring_classes(logs):
    """Two classes with random combinations: the spans I_n and the random state carried from the first class to the second."""
    from voaclass.exotic import c269
    ref = _resume_identical(_as_full(c269, "c2ring", {"nmax": 6, "L": 5, "samples": 3, "max_classes": 2}), ["class01"])
    assert len(ref["classes"]) == 2


@pytest.mark.slow
def test_resume_272_weight6_blocks(logs):
    """Two target blocks; the second dropped: W_5 is rebuilt only in the blocks it needs (about 15 minutes)."""
    from voaclass.exotic import c269
    st = _as_full(c269, "weight6", {"blocks": 2})
    ref = _resume_identical(st, ["generators"])                 # every block done: S_3, S_4 again, no W_5 at all
    keys = [k for k in stage.Units(st.unit_dir()).keys() if k.startswith("block_")]
    assert len(keys) == 2
    _resume_identical(st, [keys[1]])
    c269.STAGES["weight6"].compare(ref, c269.STAGES["weight6"].shipped())


# ------------------------------------------------------------------------------------------------ the record checks and full-run records
def _mutated(rec, f):
    import copy
    r = copy.deepcopy(rec)
    f(r)
    return r


def _fails(check, rec):
    with pytest.raises((AssertionError, KeyError)):
        check(rec)


def _ideal_runs(K, primes, per_ideal):
    return [dict(per_ideal(p, list(ideal))) for p in primes for ideal in K.ideals(p)]


def test_check_336_certificate_62bit():
    from voaclass.exotic import c333, certificate
    st = c333.STAGES["certificate"]
    primes = certificate.split_primes(c333.K, 4)
    runs = _ideal_runs(c333.K, primes, lambda p, i: {"p": p, "ideal": i, "rank_W": c333.DIM_U, "checked": 260, "failures": 0})
    rec = {"source": "computed", "bits": 62, "wmax": 5, "runs": runs, "primes": sorted(primes),
           "log10_product": sum(math.log10(p) for p in primes)}
    st.check(rec)
    st.check(st.shipped())                                              # the 21-bit record still passes
    _fails(st.check, _mutated(rec, lambda r: r["runs"].pop()))          # an ideal missing: the stated product is wrong
    three = _mutated(rec, lambda r: r.update(runs=r["runs"][:12], primes=r["primes"][1:],
                                                log10_product=sum(math.log10(p) for p in primes[:3])))
    _fails(st.check, three)                                             # three primes: 10^55.5 < 2B
    _fails(st.check, _mutated(rec, lambda r: r["runs"].append(dict(r["runs"][0]))))           # an ideal twice
    _fails(st.check, _mutated(rec, lambda r: r["runs"][5].update(failures=1)))
    _fails(st.check, _mutated(rec, lambda r: r["runs"][5].update(rank_W=[1, 0, 20, 80, 335, 1100])))
    _fails(st.check, _mutated(rec, lambda r: r["runs"][5].update(checked=259)))
    _fails(st.check, _mutated(rec, lambda r: r.update(wmax=4)))
    smoke = {"wmax": 4, "runs": [{"rank_W": c333.DIM_U[:5], "checked": 160, "failures": 0}]}
    st.compare(smoke, rec)                                              # no smoke_reference in a full-run record
    st.compare(smoke, st.shipped())
    _fails(lambda r: st.compare(r, rec), _mutated(smoke, lambda r: r["runs"][0].update(rank_W=[1, 0, 20, 80, 334])))
    if "smoke_reference" in st.shipped():                                   # image counts are compared only against a reference run
        _fails(lambda r: st.compare(r, st.shipped()), _mutated(smoke, lambda r: r["runs"][0].update(checked=161)))


@pytest.mark.parametrize("mod_name", ["c297", "c401"])
def test_check_principal_certificate_62bit(mod_name):
    import importlib
    from voaclass.exotic import certificate
    from voaclass.exotic import principal as pr
    mod = importlib.import_module(f"voaclass.exotic.{mod_name}")
    spec, st = mod.SPEC, mod.STAGES["certificate"]
    K = pr.setting(spec).K
    primes = certificate.primes_needed(pr.shipped_log10_B(spec), K)[0]
    run = {"rank_W": spec["dim_U"][:spec["w"] + 1], "checked": 537, "failures": 0, "Y_orbit": True, "y1_top_failures": 0,
           "Y0Y_dim": 271, "Y0Y_hw_total": spec["Y0Y_hw"], "Y0Y_orbits_span": True, "s2_checked_blocks": 245, "s2_failures": 0}
    rec = {"source": "computed", "bits": 62, "wmax": spec["w"], "primes": sorted(primes),
           "runs": _ideal_runs(K, primes, lambda p, i: {"p": p, "ideal": i, **run}),
           "log10_product": sum(math.log10(p) for p in primes)}
    st.check(rec)
    st.check(st.shipped())
    short = primes[:-1]
    _fails(st.check, _mutated(rec, lambda r: r.update(runs=[x for x in r["runs"] if x["p"] in short], primes=sorted(short),
                                                       log10_product=sum(math.log10(p) for p in short))))
    _fails(st.check, _mutated(rec, lambda r: r["runs"][0].update(s2_failures=1)))
    _fails(st.check, _mutated(rec, lambda r: r["runs"][0].update(ideal=r["runs"][1]["ideal"])))


@pytest.mark.parametrize("mod_name", ["c163", "c399"])
def test_check_glued_certificate_62bit(mod_name):
    import importlib
    from voaclass.exotic import certificate
    mod = importlib.import_module(f"voaclass.exotic.{mod_name}")
    st = mod.STAGES["certificate"]
    old = st.shipped()
    K = mod.construction().K
    lb = mod.STAGES["bound"].shipped()["log10_B"]                      # the bound that the check uses
    primes = certificate.primes_needed(lb, K)[0]
    ideals = [{"p": p, "sqrtD": i[0], "rank_W": mod.DIM_U, "nonzero_images": 1000, "failures": 0} for p in primes for i in K.ideals(p)]
    rec = {"source": "computed", "wmax": 5, "primes": primes, "ideals": ideals, "log10_product": sum(math.log10(p) for p in primes),
           "p0": old["p0"], "bound": {"Delta": None, "log10_B": lb}}
    st.check(rec)
    st.check(old)
    _fails(st.check, _mutated(rec, lambda r: r["ideals"].pop()))      # a prime with one ideal
    def one_prime_less(r):                        # the product below 2B, B of the shipped bound record
        q = r["primes"][-1]
        r.update(primes=r["primes"][:-1], ideals=[i for i in r["ideals"] if i["p"] != q],
                 log10_product=sum(math.log10(p) for p in r["primes"][:-1]))
    _fails(st.check, _mutated(rec, one_prime_less))
    _fails(st.check, _mutated(rec, lambda r: r["ideals"][0].update(sqrtD=r["ideals"][0]["sqrtD"] + 1)))


def test_check_272_certificate_and_xclose_62bit():
    from voaclass.exotic import c269, certificate
    ce, xc = c269.STAGES["certificate"], c269.STAGES["xclose"]
    primes = certificate.split_primes(c269.K, 5)
    rec = {"source": "computed", "bits": 62, "wmax": 5,
           "runs": _ideal_runs(c269.K, primes, lambda p, i: {"p": p, "ideal": i, "rank_W": c269.DIM_U, "checked": 155903, "failures": 0})}
    ce.check(rec)
    ce.check(ce.shipped())
    _fails(ce.check, _mutated(rec, lambda r: r.update(runs=r["runs"][:12])))                  # three primes: 10^56 < 2B
    _fails(ce.check, _mutated(rec, lambda r: r["runs"][3].update(failures=2)))
    x = {"source": "computed", "bits": 62, "wmax": 5, "complete": True,
         "runs": [{"p": r["p"], "ideal": r["ideal"], "failures": 0} for r in rec["runs"]]}
    xc.check(x)
    xc.check(xc.shipped())                                              # the 21-bit record in progress (one ideal)
    _fails(xc.check, _mutated(x, lambda r: r.update(runs=r["runs"][:12])))                    # marked complete, three primes
    xc.check(_mutated(x, lambda r: r.update(runs=r["runs"][:16], complete=False)))          # in progress: fine
    _fails(xc.check, _mutated(x, lambda r: r["runs"][0].update(failures=1)))
    _fails(xc.check, _mutated(x, lambda r: r["runs"].append(dict(r["runs"][0]))))


def test_check_272_norms_record():
    """The norm tables of No. 269: the shipped record passes; changed entries, a wrong zeta flag, a foreign acting vector or a wrong
    source fails."""
    from voaclass.exotic import c269
    st = c269.STAGES["norms"]
    rec = st.shipped()
    st.check(rec)
    _fails(st.check, _mutated(rec, lambda r: [e.update(colsum=e["colsum"] * 10) for e in r["entries"]]))
    _fails(st.check, _mutated(rec, lambda r: r["entries"][0].update(zeta=not r["entries"][0]["zeta"])))
    _fails(st.check, _mutated(rec, lambda r: r["meta"].append({"role": "letter", "g": 2})))
    _fails(st.check, _mutated(rec, lambda r: r["sources"][0].update(l1=r["sources"][0]["l1"] / 2)))

    def drop(r):                                  # the largest raising table into weight 5 deleted, B restated
        from voaclass.exotic import certificate
        top = [e for e in r["entries"] if e["kt"] == 5 and e["kt"] > e["k"]]
        r["entries"].remove(max(top, key=lambda e: e["colsum"] * e["delta"]))
        r["log10_B"] = certificate.bound_from_norms(r["meta"], r["entries"], r["sources"], c269.gram(), 5)["log10_B"]
    _fails(st.check, _mutated(rec, drop))


def test_check_163_coset_strong_zero_weights():
    from voaclass.exotic import c163
    st = c163.STAGES["coset_strong"]
    rec = st.shipped()
    st.check(_mutated(rec, lambda r: r["generators_by_weight"].update({"8": 0, "9": 0})))
    _fails(st.check, _mutated(rec, lambda r: r["generators_by_weight"].update({"8": 1})))


def test_promote_norms_end_to_end(tmp_path, monkeypatch, capsys):
    """A full-run result of No. 269's norm tables promoted through the command line: checked, the old record kept in previous/; the
    bound recomputed from the promoted record is the shipped one; a bad result is refused."""
    import shutil
    from voaclass.exotic import c269
    from voaclass.exotic.__main__ import main
    rec_dir = tmp_path / "records"
    shutil.copytree(stage.RECORDS, rec_dir)
    old = json.load(open(rec_dir / "269" / "norms.json"))
    monkeypatch.setattr(stage, "RECORDS", str(rec_dir))
    monkeypatch.setattr(stage, "LOGS", str(tmp_path / "logs"))
    st = c269.STAGES["norms"]
    stage.write_json(st.result_path(), dict(old, source="computed"))
    c269.bound_log10.cache_clear()
    assert main(["269", "--mode", "full", "--promote", "--stages", "norms"]) == 0
    assert "NOT promoted" not in capsys.readouterr().out
    assert json.load(open(rec_dir / "269" / "previous" / "norms.json")) == old
    assert abs(stage.run(c269.STAGES["bound"], "mock", log=None)["log10_B"] - old["log10_B"]) < 1e-9
    bad = dict(old, source="computed", entries=[dict(e, colsum=e["colsum"] * 10) for e in old["entries"]])
    stage.write_json(st.result_path(), bad)
    assert main(["269", "--mode", "full", "--promote", "--stages", "norms"]) == 1          # a bad result is refused
    assert "NOT promoted" in capsys.readouterr().out
    c269.bound_log10.cache_clear()


@pytest.mark.slow
def test_promote_300_ranks_end_to_end(tmp_path, monkeypatch, capsys):
    """A real heavy stage at its full parameters (300 ranks, about 2 minutes): run, promote, then the mock verification of the
    candidate with the promoted record confirms every statement."""
    import shutil
    from voaclass.exotic.__main__ import main
    rec_dir = tmp_path / "records"
    shutil.copytree(stage.RECORDS, rec_dir)
    monkeypatch.setattr(stage, "RECORDS", str(rec_dir))
    monkeypatch.setattr(stage, "LOGS", str(tmp_path / "logs"))
    assert main(["297", "--mode", "full", "--stages", "ranks"]) == 0
    assert main(["297", "--mode", "full", "--promote", "--stages", "ranks"]) == 0
    assert "NOT promoted" not in capsys.readouterr().out
    assert json.load(open(rec_dir / "297" / "ranks.json"))["source"] == "computed"
    assert (rec_dir / "297" / "previous" / "ranks.json").exists()
    assert main(["297"]) == 0


# ------------------------------------------------------------------------------------------------ locks: one process per unit
def test_unit_locks(logs):
    """A unit held by a live process raises Busy; the lock of a dead process is taken over; each() comes back to a busy item."""
    import socket
    import subprocess
    import sys
    u = stage.Units(str(logs / "logs" / "9" / "toy_x"))
    os.makedirs(u.dir)
    assert u("a", lambda: 1) == 1 and not os.path.exists(u.path("a", ".lock"))
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with open(u.path("b", ".lock"), "w") as f:
            f.write(f"{socket.gethostname()} {sleeper.pid} now\n")
        with pytest.raises(stage.Busy):
            u("b", lambda: 2)
        calls = []

        def fn(key):
            calls.append(key)
            if key == "b" and calls.count("b") == 2:
                sleeper.kill()
                sleeper.wait()
            return u(key, lambda: key.upper())
        assert stage.each(["b", "c"], fn, wait=0) == ["B", "C"] and calls.count("b") >= 2      # b: busy, then stale, then computed
    finally:
        sleeper.kill()
    with open(u.path("d", ".lock"), "w") as f:
        f.write("another-host 1 now\n")
    with pytest.raises(stage.Busy):                                 # a lock of another host is never taken over
        u("d", lambda: 4)

    def crash():
        raise Crash
    with pytest.raises(Crash):
        u("e", crash)
    assert not os.path.exists(u.path("e", ".lock")) and u("e", lambda: 5) == 5


def test_stage_lock(logs):
    """A stage that is not shared is held by one process: a second run raises Busy while the first one's lock stands."""
    import socket
    import subprocess
    import sys
    st = stage.Stage(9, "solo", lambda prm: {"v": stage.unit("x", lambda: 7)}, full={"a": 1}, heavy=True)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        os.makedirs(os.path.dirname(st.unit_dir()))
        with open(st.unit_dir() + ".lock", "w") as f:
            f.write(f"{socket.gethostname()} {sleeper.pid} now\n")
        with pytest.raises(stage.Busy):
            stage.run(st, "full", log=None)
        shared = stage.Stage(9, "many", lambda prm: {"v": stage.each([1, 2], lambda i: stage.unit(f"u{i}", lambda: i))},
                             full={"a": 1}, heavy=True, shared=True)
        assert stage.run(shared, "full", log=None) == {"v": [1, 2]}
    finally:
        sleeper.kill()
        sleeper.wait()
    assert stage.run(st, "full", log=None) == {"v": 7} and not os.path.exists(st.unit_dir() + ".lock")


def test_ideal_above_the_relations_live_part():
    """coset.CosetEngine._ideal_live (the ideal modulo the monomials that are in it because a factor is) against the ideal on all
    monomials (_ideal_part), for random relations in a small weighted polynomial ring: the same Hilbert function of the quotient,
    also when the degrees where the quotient vanishes are reloaded as "everything" (the form of a finished unit)."""
    import types
    from voaclass.exotic import coset, modp
    p = 2097143
    eng = types.SimpleNamespace(p=p)
    rng = np.random.default_rng(11)
    seen_zero = seen_mixed = 0
    for trial in range(14):
        wts = [2, 2, 3, 4][: 3 + trial % 2] if trial < 12 else [2, 3, 7, 7]       # the last two: a generator above the dead degrees
        nmax, qmax = 6, 14 if trial < 12 else 17
        mono_index = {n: {w: t for t, w in enumerate(coset._words(wts, n))} for n in range(0, qmax + 1)}
        dense = {}
        for n in range(2, nmax + 1):                          # relations of their own in the degrees <= nmax (an ideal)
            N = len(mono_index[n])
            low = coset.CosetEngine._ideal_part(eng, dense, mono_index, wts, n) if n > 2 else np.zeros((0, N), dtype=np.uint64)
            new = rng.integers(0, p, (int(rng.integers(0, 3)) if n >= 4 else 0, N)).astype(np.uint64)
            if trial >= 12 and n >= 4:                        # everything in the degrees 4, 5, 6
                new = np.eye(N, dtype=np.uint64)
            rows = np.vstack([low, new])
            dense[n] = modp.rref(rows, p)[0] if rows.shape[0] else np.zeros((0, N), dtype=np.uint64)
        rels, live, Qd, Ql = dict(dense), {}, {}, {}
        for n in range(nmax + 1, qmax + 1):
            N = len(mono_index[n])
            dense[n] = coset.CosetEngine._ideal_part(eng, dense, mono_index, wts, n)
            Qd[n] = N - dense[n].shape[0]
            lv, B = coset.CosetEngine._ideal_live(eng, rels, live, mono_index, wts, n)
            Ql[n] = len(lv) - B.shape[0]
            if Ql[n] == 0 and trial % 3 == 0:                 # as reloaded from a finished unit with Q = 0
                lv, B = np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.uint64)
            live[n], rels[n] = lv, B
            seen_zero += Ql[n] == 0
            seen_mixed += 0 < len(lv) < N
        assert Qd == Ql, (trial, Qd, Ql)
    assert seen_zero and seen_mixed


def test_statement_record(logs, records):
    """Smoke mode: the statements read the shipped record once the reduced run has been compared with it; mock and full: rec."""
    os.makedirs(os.path.join(stage.RECORDS, "999"))
    with open(os.path.join(stage.RECORDS, "999", "toy.json"), "w") as f:
        json.dump({"shipped": True}, f)
    st = stage.Stage(999, "toy", lambda prm: {"n": prm["n"]}, full={"n": 5}, smoke={"n": 2}, heavy=True,
                     compare=lambda sm, rec: True)
    small = stage.run(st, "smoke", log=None)
    assert small == {"n": 2}                                             # stage.run still returns the reduced run
    assert stage.statement_record(st, small, "smoke") == {"shipped": True}
    assert stage.statement_record(st, small, "mock") == small and stage.statement_record(st, small, "full") == small
    no_compare = stage.Stage(999, "toy", lambda prm: {"n": prm["n"]}, full={"n": 5}, smoke={"n": 2}, heavy=True)
    assert stage.statement_record(no_compare, small, "smoke") == small  # nothing compared: nothing substituted
