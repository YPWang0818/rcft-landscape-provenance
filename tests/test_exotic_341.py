"""No. 341 (voaclass.exotic.c341): the light stages (exact construction, spectra, unitarity, sectors, W, the free-field model in Python
and in C, the odd part, datum, characters), the checks of the shipped records with tamper tests, the C engines against the Python
model, the exact residuals of the shipped kernel bases, and smoke runs (dims and counts here; kernels, channels, tau, l1 under -m slow)."""
import copy
from fractions import Fraction as F

import pytest

from voaclass.exotic import c341, c341_alg, c341_ffva, c341_model, stage


def _run(name, mode="mock"):
    return stage.run(c341.STAGES[name], mode, log=None)


def _rec(name):
    return c341.STAGES[name].shipped()


@pytest.fixture(scope="module")
def model():
    return _run("model")


@pytest.fixture(scope="module")
def model_c():
    return _run("model_c")


# ------------------------------------------------------------------------------------------------ light stages
def test_construction_exact():
    r = _run("construction")
    assert c341_alg.check_construction(r)
    assert r["c_K"] == "6/5" and r["c_B"] == "17/10"


def test_construction_rejects_a_perturbed_T():
    """A coordinate of T changed: T_(1)T = 2T fails (exact)."""
    A = c341_alg.algebra()
    T = c341_alg.vectors()[0]
    k = next(iter(T.co))
    bad = T + c341_alg.KVec(c341_alg.FIELD, {k: (1, 0, 0, 0)}, 1000)
    assert not (A.prod(bad, 1, bad) - bad.scale(2)).iszero()


def test_spectra():
    r = _run("spectra")
    assert c341_alg.check_spectra(r)
    assert all(r["tops"][a]["0"]["spectrum"] == {"1/10": 1, "5/14": 1} for a in ("v", "s", "c"))
    bad = copy.deepcopy(r)
    bad["currents_42"]["0"] = {"0": 1, "2/35": 2, "1/5": 3, "3/7": 1, "3/5": 1, "6/7": 2}
    with pytest.raises(AssertionError):
        c341_alg.check_spectra(bad)


def test_unitarity_and_tamper():
    r = _run("unitarity")
    assert c341_alg.check_unitarity(r)
    for key, val in (("violated", 1), ("totally_positive", False), ("relations", 80)):
        bad = dict(r)
        bad[key] = val
        with pytest.raises(AssertionError):
            c341_alg.check_unitarity(bad)


def test_kdiv():
    K = c341_alg.FIELD
    a, b = (F(3), F(1, 2), F(-2), F(5, 7)), (F(1), F(2), F(0), F(-1))
    assert K.mul(c341_alg._kdiv(a, b), b) == a


def test_sectors():
    r = _run("sectors")
    assert c341.check_sectors(r)
    bad = copy.deepcopy(r)
    bad["sectors"]["v"]["omega_A"] = ["3/2"]
    with pytest.raises(AssertionError):
        c341.check_sectors(bad)


def test_W():
    r = _run("W")
    assert c341.check_W(r)


def test_model(model):
    assert c341.check_model(model)
    bad = dict(model)
    bad["I5"] = "1"
    with pytest.raises(AssertionError):
        c341.check_model(bad)


def test_model_c(model_c):
    assert c341.check_model_c(model_c)
    bad = copy.deepcopy(model_c)
    bad["zhu"]["singular"]["I_in_J"] = False
    bad["zhu"]["singular"]["ok"] = False
    with pytest.raises(AssertionError):
        c341.check_model_c(bad)


def test_odd(model_c):
    R = {"gprime": _rec("gprime"), "model_c": model_c}
    r = c341.st_odd(R)
    assert c341.check_odd(r)
    R["gprime"] = dict(R["gprime"], w2_over_N="6901/1037")
    with pytest.raises(AssertionError):
        c341.check_odd(c341.st_odd(R))


def test_zhu_solve_u_odd_point():
    """At the isolated point p_1 of the Zhu variety of B' the relations leave u = 19943550/26047."""
    rels = c341_ffva.zhu_relations(10)
    polys = [{f"{i},{j},{k}": str(c) for (i, j, k), c in r.items()} for r in rels]
    assert c341._zhu_solve_u(polys, F(1, 10), F(-135, 122)) == [F(19943550, 26047)]
    assert c341._zhu_solve_u(polys, F(1, 10), F(-135, 122) + 1) == []


def test_datum():
    assert c341.check_datum(_run("datum"))


@pytest.mark.slow
def test_characters():
    r = _run("characters")
    assert c341.check_characters(r)


# ------------------------------------------------------------------------------------------------ C against the Python model
def _py_vacuum_dims(nmax):
    """dim B_0'_n (n <= nmax) from the Python engine: the span of the words g_(h-1-m) u, g in {T, W, Q}."""
    import flint
    M = c341_model.Model(c341_model.Ring(None))
    gens = [(M.T, 2), (M.W, 4), (M.Q, 6)]
    basis = {0: [M.vac]}
    dims = [1]
    for n in range(1, nmax + 1):
        vecs = []
        for g, h in gens:
            for m in range(h, n + 1):
                for u in basis.get(n - m, []):
                    v = g.mode(h - 1 - m, u)
                    if v:
                        vecs.append(v)
        keys = sorted({k for v in vecs for k in v}, key=str)
        if not keys:
            basis[n], dims = [], dims + [0]
            continue
        A = flint.fmpq_mat(len(vecs), len(keys), [flint.fmpq(F(str(v.get(k, 0))).numerator, F(str(v.get(k, 0))).denominator)
                                                  for v in vecs for k in keys])
        R, rk = A.rref()
        basis[n] = [{keys[j]: R[i, j] for j in range(len(keys)) if R[i, j] != 0} for i in range(rk)]
        dims.append(rk)
    return dims


def test_vacuum_q_against_python():
    c = c341_ffva.vacuum(nv=8)
    assert c["dims"][:9] == _py_vacuum_dims(8) == c341.VAC_DIMS[:9]


def test_oddtop_against_formula():
    xs = [F(1, 3), F(2), F(27, 5)]
    N = c341_ffva.oddtop(xs)
    assert all(N[x] == F(45, 4) * x * (5 * x + 2) for x in xs)


def test_ffva_modp_against_python():
    """The modular engine (test_b0, modulo 2096221) gives the residues of c = 17/10 and (W, W) = 21377925/244."""
    import subprocess
    r = subprocess.run([c341_ffva.binary("test_b0"), "2096221", "40"], capture_output=True, text=True, timeout=600)
    p = 2096221
    txt = r.stdout + r.stderr                     # (the program ends with a product beyond its truncation; the values come first)
    assert f"c = {17 * pow(10, -1, p) % p}" in txt and f"(W,W) = {21377925 * pow(244, -1, p) % p}" in txt


def test_channel_against_record():
    rec = _rec("channels")
    E10 = c341._eig(10)
    vals = c341_ffva.channel(F(20), 0, 10, c341._chan_prime(F(20)), E10 + E10)
    assert [str(v) for v in vals] == c341._chan_values(rec, "chan_10_10_20")[:1]


# ------------------------------------------------------------------------------------------------ records and tamper tests
def test_dims_record_and_tamper():
    r = _rec("dims")
    assert c341.check_dims(r)
    bad = copy.deepcopy(r)
    bad["kernels"][0]["dim"] += 1
    with pytest.raises(AssertionError):
        c341.check_dims(bad)
    bad = copy.deepcopy(r)
    bad["kernels"][0]["log10_bound"] = bad["kernels"][0]["log10_product"] + 1
    with pytest.raises(AssertionError):
        c341.check_dims(bad)
    bad = copy.deepcopy(r)
    bad["kernels"][0]["primes"][0] = 2097143                     # not split in Q(sqrt5, i)
    with pytest.raises(AssertionError):
        c341.check_dims(bad)
    bad = copy.deepcopy(r)
    bad["kernels"] = bad["kernels"][1:]
    with pytest.raises(AssertionError):
        c341.check_dims(bad)


def test_counts_record_and_tamper():
    r = _rec("counts")
    assert c341.check_counts(r)
    bad = copy.deepcopy(r)
    next(iter(bad["primes"].values()))["6"]["B_primaries"] = 2
    with pytest.raises(AssertionError):
        c341.check_counts(bad)


def test_l1_record_and_tamper():
    r = _rec("l1")
    assert c341.check_l1(r)
    for key in ("I3", "C"):
        bad = copy.deepcopy(r)
        bad["values"][key] = "1"
        with pytest.raises(AssertionError):
            c341.check_l1(bad)


def test_gprime_tau_records_and_tamper():
    assert c341.check_gprime(_rec("gprime"))
    r = _rec("tau")
    assert c341.check_tau(r)
    bad = copy.deepcopy(r)
    bad["residuals"]["T"]["log10_bound"] = r["primes_log10_product"] + 1
    with pytest.raises(AssertionError):
        c341.check_tau(bad)


def test_channels_record_and_tamper():
    r = _rec("channels")
    assert c341.check_channels(r)
    bad = copy.deepcopy(r)
    bad["channels"]["chan_27o5_27o5_8"]["A"][1] = "5"
    with pytest.raises(AssertionError):
        c341.check_channels(bad)


def test_channels_merge():
    """merge_channels (promote of a full run): a run with the record's coefficients gives the record back (with its blocks and
    vacuum series); a run with one changed coefficient or a missing channel is refused."""
    r = _rec("channels")
    run = {"source": "computed", "channels": {n: (c.get("A") or c.get("K")) for n, c in r["channels"].items()}}
    m = c341.merge_channels(run, r)
    assert c341.check_channels(m) and m["vacuum"] == r["vacuum"] and m["virasoro_blocks"] == r["virasoro_blocks"]
    assert all(c341._chan_values(m, n) == c341._chan_values(r, n) for n in r["channels"])
    bad = copy.deepcopy(run)
    bad["channels"]["tchan_k3"] = bad["channels"]["tchan_k3"][:-1] + ["1/7"]
    with pytest.raises(AssertionError):
        c341.merge_channels(bad, r)
    bad = copy.deepcopy(run)
    del bad["channels"]["pchan_k8"]
    with pytest.raises(AssertionError):
        c341.merge_channels(bad, r)


def test_crossing_certificates_and_tamper():
    r = _rec("crossing")
    assert c341.check_crossing(r)
    res = c341.certify_crossing(r)
    assert res["tau_exact_n14"]["kernel_dim"] == 1 and res["tau_exact_n14"]["certificate_rows"] == ["N8", "tau8"]
    bad = copy.deepcopy(r)
    bad["systems"]["tau_exact_n14_certificate"]["lambda"][0] = "1"
    with pytest.raises(AssertionError):
        c341.check_crossing(bad)
    bad = copy.deepcopy(r)
    bad["systems"]["mixed_exact_k15_certificate"]["lambda"][1] = "-1"
    with pytest.raises(AssertionError):
        c341.check_crossing(bad)


def test_nilpotent_record_and_tamper():
    r = _rec("nilpotent")
    assert c341.check_nilpotent(r)
    for k, v in (("coordinates", 2740), ("elements", 2741), ("nonzero_coefficients", 0)):
        bad = copy.deepcopy(r)
        bad["relations"]["X"][k] = v
        with pytest.raises(AssertionError):
            c341.check_nilpotent(bad)


def test_smoke_nilpotent():
    assert _run("nilpotent", "smoke")["relations"]["W3"]["elements"] == 65


def test_nilpotent_rejects_a_false_relation(tmp_path):
    """The program without the elements omega_(-1) x and Q_(-1) x: W^3 is not in C_2(B_0') alone, and the comparison fails."""
    import os
    import subprocess
    src = os.path.join(stage.ROOT, "c-src", "ffva")
    with open(os.path.join(src, "nilp_q.c")) as f:
        code = f.read()
    line = "span_modes(&s, 12, 0, -1, -1); span_modes(&s, 12, 2, -1, -1);"
    assert code.count(line) == 1
    (tmp_path / "bad.c").write_text(code.replace(line, ""))
    subprocess.run(["gcc", "-O2", "-std=gnu11", "-w", f"-I{src}", "-I/usr/include/flint", "-o", str(tmp_path / "bad"), str(tmp_path / "bad.c"),
                    os.path.join(src, "ffq.c"), os.path.join(src, "ffva.c"), "-lflint", "-lgmp", "-lm"], check=True)
    out = subprocess.run([str(tmp_path / "bad"), "2096221", "12"], capture_output=True, text=True)
    assert out.returncode != 0 and "not in the span" in out.stderr


def test_record_only_stages_refuse_full():
    with pytest.raises(NotImplementedError):
        c341.STAGES["crossing"].compute({})


# ------------------------------------------------------------------------------------------------ smoke runs
def test_smoke_counts():
    r = _run("counts", "smoke")
    assert r["C"] == {"2": 2, "3": 2} and r["kerLA"] == {"2": 1, "3": 1}
    bad = copy.deepcopy(r)
    bad["C"]["3"] = 3
    with pytest.raises(AssertionError):
        c341.compare_dims(bad, None)


@pytest.mark.slow
def test_smoke_dims_exact():
    """The exact reconstruction (2 primes of 62 bits x 4 ideals, dense kernels, exact check over K) of C_2, C_3, (C_a)_{3/2, 5/2}."""
    r = _run("dims", "smoke")
    assert len(r["kernels"]) == 8 and all(k["exact"] for k in r["kernels"])
    bad = copy.deepcopy(r)
    bad["kernels"][1]["dim"] = 3
    with pytest.raises(AssertionError):
        c341.check_dims(bad)


def test_kernel_residual_exact_and_oracle():
    """The CRT residual of voaclass.exotic.residual against exact arithmetic over K, on (C_v)_{3/2} (68 states): the shipped vector
    passes both; a vector with one coordinate changed fails both."""
    from voaclass.exotic import residual
    r = c341.kernel_block("v", 1, oracle_max=100)
    assert r["T"]["zero"] and r["T"]["oracle"] and r["omega_K"]["zero"] and r["omega_K"]["oracle"] and r["rank_mod_p"] == 1
    blk = next(b for b in c341.load_kernels()["blocks"] if b["sector"] == "v" and b["level"] == 1)
    v = {int(j): tuple(F(x) for x in c) for j, c in blk["vectors"][0].items()}
    j0 = next(iter(v))
    bad = dict(v)
    bad[j0] = tuple(x + F(1, 7) if t == 1 else x for t, x in enumerate(v[j0]))
    S, w = c341._kernel_sector("v", 1)
    n = S.size(1, (0,))
    T = c341_alg.vectors()[0]
    good, wrong = residual.residuals(c341_alg.FIELD, lambda: [(0,) + tuple(S.modes(list(T.co), 1, 2, (0,), 1, (0,)))], T, w, [v, bad], n)
    assert good["zero"] and not wrong["zero"]
    ent = c341_alg.op_block(T, 1, S, 1, (0,))
    assert residual.residual_fractions(c341_alg.FIELD, ent, w, v, n) and not residual.residual_fractions(c341_alg.FIELD, ent, w, bad, n)


def test_kernels_record_and_tamper():
    r = _rec("kernels")
    assert c341.check_kernels(r)
    big = {(b["sector"], b["weight"]): b for b in r["blocks"]}
    assert big[("0", "5")]["states"] == 46368 and big[("0", "4")]["states"] == 9924
    for key in (("0", "5"), ("v", "7/2")):
        bad = copy.deepcopy(r)
        b = next(b for b in bad["blocks"] if (b["sector"], b["weight"]) == key)
        b["T"]["zero"] = False
        with pytest.raises(AssertionError):
            c341.check_kernels(bad)
    bad = copy.deepcopy(r)
    bad["blocks"][0]["omega_K"]["log10_primes"][0] = bad["blocks"][0]["omega_K"]["log10_bound"][0]
    with pytest.raises(AssertionError):
        c341.check_kernels(bad)
    bad = copy.deepcopy(r)
    bad["blocks"] = [b for b in bad["blocks"] if b["weight"] != "5"]
    with pytest.raises(AssertionError):
        c341.check_kernels(bad)


@pytest.mark.slow
def test_smoke_kernels():
    """The blocks of at most 1728 states, exactly (CRT residuals) and with the oracle over K, against the record."""
    r = _run("kernels", "smoke")
    assert len(r["blocks"]) == 8 and all(b["T"]["oracle"] for b in r["blocks"])


def test_joint_record_and_tamper():
    r = _rec("joint")
    assert c341.check_joint(r)
    assert c341.joint_expected(F(7, 2), True) == {"0": 1, "3/2": 1, "7/2": 2}
    bad = copy.deepcopy(r)
    bad["C_v"][str(r["primes"][0])]["7/2"]["joint"] = {"0": 1, "3/2": 1, "7/2": 1, "1/10": 1}
    with pytest.raises(AssertionError):
        c341.check_joint(bad)


def test_crossing_systems_recomputed_and_tamper():
    r = _rec("crossing")
    res = c341.recompute_systems(r)
    assert all(v["ok"] for v in res.values()) and res["ttp_exact_n20"]["cauchy_schwarz_equalities"] == [14, 18, 20]
    bad = copy.deepcopy(r)
    m = bad["matrices"]["tau_exact_n14"]
    m["entries"][m["cols"] - 1] = str(F(m["entries"][m["cols"] - 1]) + 1)       # change the right side of the first equation
    with pytest.raises(AssertionError):
        c341.check_crossing(bad)


@pytest.mark.slow
def test_smoke_channels():
    r = _run("channels", "smoke")
    assert len(r["channels"]) == 6
    bad = copy.deepcopy(r)
    bad["channels"]["tchan_k12"][2] = "1"
    with pytest.raises(AssertionError):
        c341.compare_channels(bad, _rec("channels"))


@pytest.mark.slow
def test_smoke_tau():
    r = _run("tau", "smoke")
    assert r["residual_T_nonzero"] == 0 and r["residual_omega_A_nonzero"] == 0


@pytest.mark.slow
def test_smoke_l1():
    r = _run("l1", "smoke")
    assert r["values"]["I1"] == "49140100/643977"


@pytest.mark.slow
def test_verify_mock():
    res = c341.verify("mock", log=None)
    assert res["ok"], [s["label"] for s in res["statements"] if not s["ok"]]


# ------------------------------------------------------------------------------------------------ the nilpotency inputs (point argument)
def test_beta2_exact():
    r = _run("beta2")
    assert c341.check_beta2(r)
    bad = dict(r, invariant="1|0")
    with pytest.raises(AssertionError):
        c341.check_beta2(bad)


def test_E1_and_tamper():
    e1 = _rec("fibres")
    res = c341.check_E1(e1)
    assert res["primes_contradiction"] == 11
    bad = copy.deepcopy(e1)
    k = next(iter(bad["primes"]))
    bad["primes"][k]["vals"]["('N', 12, 0, 0)"] += 1
    with pytest.raises(AssertionError):
        c341.check_E1(bad)


def test_cauchy_schwarz_phi():
    r = _rec("crossing")
    assert c341.cauchy_schwarz_phi(r) == [10, 16, 20]
    bad = copy.deepcopy(r)
    bad["systems"]["mixed_certificate_k14"]["solution"]["D16"] = "1"
    assert c341.cauchy_schwarz_phi(bad) == [10, 20]


def test_classes_record_and_tamper():
    r = _rec("classes")
    assert c341.check_classes(r)
    assert len(c341.class_blocks("MM")) == 25 and len(c341.class_blocks("NM")) == 10
    bad = copy.deepcopy(r)
    bad["families"]["MM"]["rows"][0][-1] = False
    with pytest.raises(AssertionError):
        c341.check_classes(bad)
    bad = copy.deepcopy(r)
    bad["families"]["MM"]["rows"].pop()                   # an incomplete list of blocks
    with pytest.raises(AssertionError):
        c341.check_classes(bad)


def test_every_class_needed_is_in_a_block():
    """Weights <= 16 in M x M, <= 18 and = 20 in N_10 x M: every class but those of phi_10 and its partner is a column of a block."""
    seen = {(c[0], c[1], c[2]) for fam in ("MM", "NM") for b in c341.class_blocks(fam) for c in b[3]}
    need = {(m, x, s) for m, y in (("M_14", F(67, 5)), ("M_18", F(87, 5)), ("P_39/2", F(97, 5))) for s in (0, 1, 3, 4)
            for x, h in (("sigma", F(1, 10)), ("sigma'", F(3, 5)), ("dsigma", F(11, 10))) if h + y + c341._SL[s] <= 20}
    need |= {("N_10", "1", 3), ("N_10", "1", 4), ("N_16", "1", 0)}
    assert need <= seen


@pytest.mark.slow
def test_smoke_classes():
    assert c341.check_classes(_run("classes", "smoke"), ("NM",), 1)


def test_factb_record_and_tamper():
    r = _rec("factb")
    assert c341.check_factb(r)
    bad = copy.deepcopy(r)
    rows = next(iter(bad["modules"]["27/5"].values()))
    rows[5][3] = 1                                        # a class at doubled weight 5
    with pytest.raises(AssertionError):
        c341.check_factb(bad)


def test_E1_corner_cases():
    e1 = copy.deepcopy(_rec("fibres"))
    k = next(iter(e1["primes"]))
    v = e1["primes"][k]["vals"]
    v["('V', 12, 0, 0)"] = [0]                            # alpha = 0: a corner case
    with pytest.raises(AssertionError):
        c341.check_E1(e1)


@pytest.mark.slow
def test_smoke_factb():
    r = _run("factb", "smoke")
    assert c341.check_factb(r, full=False)


# ------------------------------------------------------------------------------------------------ the crossing systems and the odd vector
def test_virasoro_blocks_from_the_null_vector():
    from voaclass.exotic import c341_crossing as cx
    rec = _rec("channels")["virasoro_blocks"]
    assert cx.virasoro_block(F(0), 20) == [F(x) for x in rec["T0"]] and cx.virasoro_block(F(3, 5), 20) == [F(x) for x in rec["T1"]]
    with pytest.raises(ArithmeticError):
        cx.virasoro_block(F(1, 10), 3)                    # not in the fusion of 3/5 with itself


def test_the_mixed_crossing_systems_are_assembled():
    r = c341.st_assemble({"nvs": (14, 16, 20)})
    assert c341.check_assemble(r)
    r["systems"].pop("phi_exact_n20")
    with pytest.raises(AssertionError):
        c341.check_assemble(r)


def test_gprime_smoke_and_tamper():
    assert _run("gprime", "smoke")["dims"] == {"v": 0, "s": 1, "c": 0}
    for change in ({"eigenvector": False}, {"w2_over_N": "6901/1037"}, {"dims": {"v": 1, "s": 1, "c": 0}}):
        with pytest.raises(AssertionError):
            c341.check_gprime(dict(_rec("gprime"), **change))


def test_types_stage():
    """The six curve types: a light stage of No. 341 (exact lowest lines in lattice modules); a type without a line is refused."""
    import copy
    import pytest
    from voaclass.exotic import c341, c341_types
    r = c341.STAGES["types"].run("mock") if hasattr(c341.STAGES["types"], "run") else c341_types.verify()
    assert c341_types.check(r)
    bad = copy.deepcopy(r)
    bad["types"][0]["dim_line"] = 0
    with pytest.raises(AssertionError):
        c341_types.check(bad)
    bad = copy.deepcopy(r)
    bad["types"].pop()
    with pytest.raises(AssertionError):
        c341_types.check(bad)


def test_vacuum_weight20_layout():
    """A record at nv = 20 (all 21 coefficients computed, none derived) is accepted when it equals the record channels, and refused
    with one changed coefficient; the nv = 18 layout is unchanged."""
    import copy
    from fractions import Fraction as F
    from voaclass.exotic import c341_vacuum as cv
    vac = cv.channels_vacuum()
    assert cv._layout(18) == {"computed": list(range(19)), "derived": [19], "checked": list(range(20)), "unchecked": [20],
                              "weight20": cv.WEIGHT20}
    lay = cv._layout(20)
    assert lay["derived"] == [] and lay["checked"] == list(range(21)) and lay["unchecked"] == [] and lay["weight20"] == cv.WEIGHT20_DONE
    with pytest.raises(ValueError):
        cv._layout(22)
    rec = {"source": "computed", "nv": 20, "selection_prime": cv.P, "series": {}, "derived": {}, "symmetric": {}, "agree": {},
           "record_length": cv.LENGTH, "checked_weights": lay["checked"], "computed_weights": lay["computed"], "derived_weights": [],
           "unchecked_weights": [], "checked": "21 of 21 coefficients of each series", "weight20": cv.WEIGHT20_DONE,
           "channels_vacuum_sha256": cv._digest(vac), "all_agree": True}
    for name, (x1, x2) in cv.SERIES.items():
        rec["series"][name] = {"x1": x1, "x2": x2, "computed": list(vac[name]), "dims": c341.VAC_DIMS[:21], "strong_generation": True}
        rec["derived"][name], rec["symmetric"][name], rec["agree"][name] = {}, True, True
    assert cv.check(rec)
    bad = copy.deepcopy(rec)
    bad["series"]["S0"]["computed"][20] = str(F(bad["series"]["S0"]["computed"][20]) + 1)
    with pytest.raises(AssertionError):
        cv.check(bad)
