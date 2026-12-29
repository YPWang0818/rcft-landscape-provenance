"""The partners of stage A (data/stage_a/partners.json.gz) that the commutant test can use.

The test needs W, the partner at central charge 24 - c, to be a conformal extension of an affine VOA L_g~(k) with W_1 = g~
semisimple.  From the names of the factors of a partner record:

    "B10,1", "E7,1", "A1,1^2"               affine VOAs L_g(k)
    "A17,1/<...>", "C8,1/<...>"            simple-current extensions of L_g(k)
    "Ex(A1,5 E7,1)", "[SO(24)_1 x SO(3)_1]/Z_2", "[SU(2)_7 x SU(2)_1]/Z_2"
                                           extensions of the product of the affine VOAs named inside
    "SU(n)_k", "Sp(2n)_k", "SO(n)_k", "(E7)_1", "(G2)_1^2"
                                           A_{n-1}, C_n, B/D (SO(6) = A3, SO(5) = B2, SO(4) = A1 + A1, SO(3)_k = A1 at
                                           level 2k), E7, ...
Anything else (minimal models M(p,q), L_c, W-algebras, parafermions, u(1)s, lattices, SO(2), SO(1), commutants, "E8,1 (...)")
makes the partner ineligible.  The partner is accepted only when the affine algebra g~ read off the names has
dim g~ = n_1(W) (the coefficient of q in W's vacuum character: an extension adds no currents) and Sugawara central charge
c(W) (the extension is conformal).

    algebra(partner) -> ([(name, level)], None) or (None, reason)
"""
import re
from fractions import Fraction as F

from . import lie


class Ineligible(Exception):
    pass


def _split_top(s, sep=" x "):
    out, depth, cur, i = [], 0, "", 0
    while i < len(s):
        ch = s[i]
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if depth == 0 and s.startswith(sep, i):
            out.append(cur)
            cur, i = "", i + len(sep)
            continue
        cur += ch
        i += 1
    out.append(cur)
    return out


def _so(n, k):
    if n >= 7 and n % 2:
        return [(f"B{(n - 1) // 2}", k)]
    if n >= 8 and n % 2 == 0:
        return [(f"D{n // 2}", k)]
    if n == 6:
        return [("A3", k)]
    if n == 5:
        return [("B2", k)]
    if n == 4:
        return [("A1", k), ("A1", k)]
    if n == 3:
        return [("A1", 2 * k)]
    raise Ineligible(f"SO({n})")


def _name(s, n):
    return f"{s}{n}" if s in "ABCD" else f"{s}{n}"


def factor(t):
    t = t.strip()
    m = re.fullmatch(r"([A-G])(\d+),(\d+)(?:\^(\d+))?", t)
    if m:
        return [(f"{m[1]}{m[2]}", int(m[3]))] * int(m[4] or 1)
    m = re.fullmatch(r"([A-G])(\d+),(\d+)/<.*>", t)
    if m:
        return [(f"{m[1]}{m[2]}", int(m[3]))]
    m = re.fullmatch(r"SU\((\d+)\)_(\d+)/Z_\d+", t)        # simple-current extension of A_{n-1},k
    if m:
        return [(f"A{int(m[1]) - 1}", int(m[2]))]
    m = re.fullmatch(r"SU\(2\)_(\d+) D", t)               # the D-type (simple-current) extension of A1,k
    if m:
        return [("A1", int(m[1]))]
    m = re.fullmatch(r"SU\((\d+)\)_(\d+)", t)
    if m:
        return [(f"A{int(m[1]) - 1}", int(m[2]))]
    m = re.fullmatch(r"Sp\((\d+)\)_(\d+)", t)
    if m:
        n = int(m[1]) // 2
        return [(f"C{n}" if n >= 2 else "A1", int(m[2]))]
    m = re.fullmatch(r"SO\((\d+)\)_(\d+)", t)
    if m:
        return _so(int(m[1]), int(m[2]))
    m = re.fullmatch(r"\(([EFG])(\d)\)_(\d+)(?:\^(\d+))?", t)
    if m:
        return [(f"{m[1]}{m[2]}", int(m[3]))] * int(m[4] or 1)
    m = re.fullmatch(r"Ex\((.*)\)", t)
    if m:
        out = []
        for u in m[1].split():
            out += factor(u)
        return out
    m = re.fullmatch(r"\[(.*)\]/Z_\d+(?:\^\d+)?", t)
    if m:
        out = []
        for u in _split_top(m[1]):
            out += factor(u)
        return out
    raise Ineligible(t)


def _canonical(name):
    """B1 -> A1 at twice the level is handled by _so; C2 -> B2 (same algebra)."""
    return "B2" if name == "C2" else name


def algebra(partner):
    """([(name, level)], None) when the commutant test can use the partner, else (None, reason)."""
    try:
        fs = []
        for n in partner["names"]:
            for u in _split_top(n):
                fs += factor(u)
    except Ineligible as e:
        return None, f"not affine: {e}"
    fs = [(_canonical(n), k) for n, k in fs]
    for n, k in fs:
        try:
            lie.root(n)
        except Exception:
            return None, f"unknown factor {n}"
    dim = sum(lie.info(n)[0] for n, _ in fs)
    cs = sum(lie.c_sug(*lie.info(n), k) for n, k in fs)
    if dim != int(partner["rows"][0][1]):
        return None, f"new currents: dim g~ = {dim}, n_1(W) = {partner['rows'][0][1]}"
    if cs != F(partner["c"]):
        return None, f"not conformal: c(g~) = {cs}, c(W) = {partner['c']}"
    return sorted(fs), None


def status(partner):
    """The status of a partner as a VOA: "proved" for affine VOAs, minimal models, lattice VOAs, their products and
    extensions (simple-current or other extensions that stage A's list records as constructed), and "hypothesis commutant"
    when a factor is a commutant (coset) whose C2-cofiniteness is assumed (Hypothesis commutant of doc/trust-base.md)."""
    for n in partner["names"]:
        if "Com" in n or re.search(r"/\(|/SU\(2\)|\^D", n):
            return "hypothesis commutant"
    return "proved"
