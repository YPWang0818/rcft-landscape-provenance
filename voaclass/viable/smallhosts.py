"""Partners for the commutant test with holomorphic hosts of central charge 8 and 16 (doc/stage-b-viable.md).

A partner W of a vector on the datum D at central charge c is a VOA on the complex conjugate datum with c + c_W = 8
(host V_E8) or 16 (hosts V_E8^2, V_D16+): V (x) W extends to the host (gluing principle).  Partners W (x) E8,1 at 24 - c
give nothing more (E8,1 is an ideal of the host's weight-one algebra), so these small hosts are where partners
missing from stage A's list (which has no holomorphic factor) can act.  Two sources, both from this repository:

  (a) identified  the identified candidates on the conjugate datum: the window representative of the conjugate datum is
                  at 8 - c, so these are partners for the host V_E8.  Its modules, lowest weights and characters are
                  those of data/candidates.json; the matching with the objects of D is a bijection p with
                  S-hat_conj(p a, p b) = conj S-hat(a, b) and h(p a) = -h(a) mod 1, found and checked exactly in Q(zeta_N).
                  The partner's status: its identification and the hypotheses it uses (voaclass.identify.conditions).
  (b) partners.json  the partners of the classification with hosts of central charge 8 and 16 (data/partners.json:
                  simple-current extensions of affine VOAs), with the bijection certified by voaclass.gluing.partner;
                  the top spaces below weight one are read off the orbits of the labels (no fixed point below weight one,
                  else the partner is skipped).  These partners belong to identified candidates: a soundness control.

    partners(atlas_id) -> [{"names", "c", "h", "rows", "row_map", "host", "source", "status", "glue_check"}]
"""
import functools
import json
import math
import os
from fractions import Fraction as F

from .. import affine, data
from ..stage_a import atlas
from ..stage_a.atlas import field_of


@functools.lru_cache(maxsize=None)
def _data():
    return {d.atlas_id: d for d in atlas.selection()}


@functools.lru_cache(maxsize=None)
def conjugate_maps(aid, bid):
    """The bijections p (objects of datum aid -> objects of datum bid) with S-hat_b(p a, p a') = conj S-hat_a(a, a') and
    spin_b(p a) = -spin_a(a) mod 1, vacuum to vacuum; exact (both in Q(zeta_N), N the lcm of the conductors)."""
    A, B = _data()[aid], _data()[bid]
    if A.rank != B.rank:
        return ()
    Fd = field_of(math.lcm(A.N, B.N))
    SA = [[Fd.parse(x) for x in row] for row in A.S_strings]
    SB = [[Fd.parse(x) for x in row] for row in B.S_strings]
    cA = [[Fd.conj(x) for x in row] for row in SA]
    r = A.rank
    hA, hB = A.spins, B.spins
    out, p, used = [], [None] * r, [False] * r

    def rec(i):
        if i == r:
            out.append(tuple(p))
            return
        for j in range(r):
            if used[j] or (hA[i] + hB[j]) % 1 != 0 or (i == 0) != (j == 0):
                continue
            if SB[j][j] != cA[i][i] or any(SB[j][p[l]] != cA[i][l] for l in range(i)):
                continue
            p[i], used[j] = j, True
            rec(i + 1)
            p[i], used[j] = None, False
    rec(0)
    return tuple(out)


@functools.lru_cache(maxsize=None)
def conjugates(aid):
    """[(bid, p)] for the data bid conjugate to aid (one bijection p each; the others differ by automorphisms)."""
    A = _data()[aid]
    out = []
    for bid, B in _data().items():
        if B.rank != A.rank or (A.c_mod8 + B.c_mod8) % 8 != 0:
            continue
        if sorted(A.spins) != sorted((-x) % 1 for x in B.spins):
            continue
        ms = conjugate_maps(aid, bid)
        if ms:
            out.append((bid, ms[0]))
    return out


def _identified(aid):
    from .. import identify
    ids = {x["index"]: x for x in json.load(open(os.path.join(atlas.ROOT, "data", "identifications.json")))["identifications"]}
    out = []
    for bid, p in conjugates(aid):
        for cand in data.candidates():
            if cand["atlas_id"] != bid or int(cand["index"]) not in ids:
                continue
            n = int(cand["index"])
            spec = ids[n]["spec"]
            if spec["kind"] == "catalogue":
                names = list(spec["models"])
            elif spec["kind"] == "sce":
                names = list(spec["blocks"])
            else:
                continue
            inv = {m: a for a, m in enumerate(p)}                      # module m of W (object of bid) -> object of aid
            try:
                hyp = identify.conditions(n)
            except Exception as e:                                     # recorded, never hidden
                hyp = [f"unknown ({type(e).__name__})"]
            out.append({"names": names, "c": str(cand["c"]), "h": [str(x) for x in cand["h"]],
                        "rows": [list(r) for r in cand["characters"]], "row_map": [inv[m] for m in range(len(p))],
                        "host": int(F(cand["c"]) + _data()[aid].c), "source": f"identified candidate No. {n}",
                        "glue_check": True,
                        "status": "proved" if not hyp else "hypotheses: " + ", ".join(map(str, hyp))})
    return out


def _block_dim(key, lab):
    from ..gluing.partner import parse_block
    s, n, k = parse_block(key)
    return affine.weyl_dimension(affine.root_data(s, n), lab)


def _from_partners_json(aid):
    from ..gluing import partner as gp
    out = []
    for e in data._load("partners.json")["partners"]:
        cand = data.candidate(e["index"])
        if cand["atlas_id"] != aid:
            continue
        try:
            prt = gp.Partner(e["blocks"], e["generators"])
            cert = gp.certify(prt, aid, cand["c"], e["host"])
            if not cert.get("certified"):
                continue
            rec = _tops(prt, e, cert)
        except (KeyError, TypeError, ValueError, NotImplementedError):    # a label layout this reader does not know
            rec = None
        if rec is not None:
            out.append(rec)
    return out


def _tops(prt, e, cert):
    from ..gluing import partner as gp
    if True:
        cat = prt.category()
        rows, hs, ok = [], [], True
        for lab, h in zip(cat.labels, cat.h):
            if e["generators"]:
                orbit, copy = lab
                stab = sum(1 for l2 in cat.labels if l2[0] == orbit)
                tops = [lam for lam in orbit if prt.h(lam) == h]
                if stab > 1 and h < 1:
                    ok = False
                    break
            else:
                tops = [lab]
            dim = sum(math.prod(_block_dim(b, x) for b, x in zip(e["blocks"], lam)) for lam in tops)
            rows.append([dim])
            hs.append(h)
        if not ok:
            return None
        # n_1(W): the currents of the blocks and the states of weight one in the vacuum orbit (new currents)
        dimg = sum(affine.root_data(*gp.parse_block(b)[:2]).dim for b in e["blocks"])
        vac = cat.labels[0][0] if e["generators"] else [cat.labels[0]]
        new = sum(math.prod(_block_dim(b, x) for b, x in zip(e["blocks"], lam)) for lam in vac if prt.h(lam) == 1)
        rows[0] = [1, dimg + new]
        return ({"names": list(e["blocks"]), "c": str(prt.c), "h": [str(x) for x in hs], "rows": rows,
                    "row_map": list(cert["bijection"]), "host": e["host"], "glue_check": False,
                    "source": f"data/partners.json (No. {e['index']})", "status": "proved"})


def partners(aid):
    return _identified(aid) + _from_partners_json(aid)
