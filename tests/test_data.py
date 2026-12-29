from fractions import Fraction

from voaclass import data


def test_counts():
    assert len(data.candidates()) == 596
    assert [c["index"] for c in data.candidates()] == list(range(1, 597))
    # 17 vectors without a number: five that the weight-one structure of stage A removes, twelve that stage B excludes
    rem = data.removed()
    assert len(rem) == 17 and all("index" not in c for c in rem)
    assert sorted(c["key"] for c in rem if c["removed"] == "weight-one structure") == [
        "B09-00272/1", "B12-00057/1,1,1", "B12-00061/0,0,3", "B12-00084/1", "B12-00200/0,0,1"]
    assert sum(1 for c in rem if c["removed"] == "stage B: the tests from the currents") == 12
    assert data.candidate("B09-00272/1")["removed"] == "weight-one structure" and "removed" not in data.candidate(240)


def test_modular_S_is_a_representation():
    from flint import acb, ctx
    ctx.prec = 192                                        # the products below are formed at this precision
    for aid in ("B02-00000", "B07-00006", "B12-00343"):
        d = data.datum(aid)
        S = data.modular_S(d, 128)
        r = d["rank"]
        conj = data.conjugation(d)
        c = Fraction(d["c"])
        for i in range(r):
            for j in range(r):
                s2 = sum((S[i][k] * S[k][j] for k in range(r)), acb(0))          # S^2 = C, to 100 bits
                assert (s2 - (1 if conj[i] == j else 0)).abs_upper() < 2.0 ** -100
                assert (S[i][j] - S[j][i]).abs_upper() < 2.0 ** -100
        # (S T)^3 = S^2 with T = exp(2 pi i (h - c/24))
        import cmath
        T = [cmath.exp(2j * cmath.pi * float(Fraction(h) - c / 24)) for h in d["spins"]]
        Sc = [[complex(z) for z in row] for row in S]
        ST = [[Sc[i][j] * T[j] for j in range(r)] for i in range(r)]
        mul = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(r)) for j in range(r)] for i in range(r)]
        M3 = mul(ST, mul(ST, ST))
        for i in range(r):
            for j in range(r):
                assert abs(M3[i][j] - (1 if conj[i] == j else 0)) < 1e-10


def test_candidate_weights_match_the_datum():
    for c in data.candidates():
        d = data.datum(c["atlas_id"])
        assert [Fraction(h) % 1 for h in c["h"]] == [Fraction(s) for s in d["spins"]]
        assert c["conjugate"] == data.conjugation(d)
