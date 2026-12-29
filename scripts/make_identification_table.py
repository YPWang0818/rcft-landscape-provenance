"""Write the table of identified candidates (Appendix B) into the paper (the block "identifications" between its
GENERATED lines, in paper/sections/B-identifications.tex), from
data/identifications.json.

One row per identified candidate: its number, the family of the construction (Section of Part II), the name of the
vertex operator algebra (data/voa_names.json, scripts/make_voa_names.py) with a note where the name leaves something out or Part II proves the
identification with another construction (OVERRIDE), and the hypotheses that its route uses (voaclass.identify.conditions); identified candidates without a specification (PENDING, none at present) would
be included with the mark P.  Families: S, L, C, O as in Part II, M for the three tensor products across families.

    python scripts/make_identification_table.py
"""
import json
import os
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from voaclass import data, identify          # noqa: E402
from voaclass.classify import host24         # noqa: E402
from paper_splice import splice              # noqa: E402

FAMILY = {"catalogue": "S", "sce": "S", "explicit": "S",
          "vl_plus": "L", "lattice_orbifold": "L", "lattice_s3": "L", "e8_s3": "L",
          "e8_commutant": "C", "e16_commutant": "C", "d16_commutant": "C", "ambient_commutant": "C", "coset": "C",
          "inner_orbifold": "O", "so3_orbifold": "O", "s3_orbifold": "O", "fixed_point_subalgebra": "O",
          "orbifold_commutant": "O", "mirror_extension": "O", "u1_coset_extension": "O", "sl3_parafermion_extension": "O"}
NAMES = json.load(open(os.path.join(ROOT, "data", "voa_names.json")))["names"]
# the marks: the hypotheses that the route of the identification uses (voaclass.identify.conditions; Part II,
# "Status")
HYP = {"commutant hypothesis": r"\ref{hyp:commutant}", "completeness of the Atlas": r"\ref{hyp:atlas}"}
# candidates whose construction in Part II (the route of the identification) differs from the specification recorded in
# data/identifications.json, which builds the same characters: {index: (family, construction in the notation of the paper)}
OVERRIDE = {
    33: ("L", r"proved as $V_{E_6}^{\mathbb Z_2}$, fixed points of the diagram automorphism"),
    134: ("S", r"glued from $\Ex_{\mathbb Z_2}(A_{1,16})$ and $\mathcal M(18,17)_D$, with a twist of order $2$"),
    142: ("L", r"element of order $3$: $e^{2\pi iv(0)/3}$, $(v,v)=2$"),
    143: ("L", r"element of order $3$: $e^{2\pi iv(0)/3}$, $(v,v)=4$"),
    164: ("L", r"element of order $3$: $e^{2\pi iv(0)/3}$, $(v,v)=6$"),
    237: ("O", r"proved as $(G_{2,1}\otimes G_{2,1})^{\mathbb Z_2}$, fixed points of the exchange of the factors"),
    259: ("S", r"glued from $\Ex_{\mathbb Z_2}(A_{1,8})$ and $\mathcal M(6,5)$"),
    305: ("S", r"glued from $\Ex_{\mathbb Z_2}(D_{5,1}\otimes\mathcal M(5,4))$ and $\mathcal M(12,11)_{E_6}$"),
    369: ("O", r"proved as an extension of $\mathrm{PF}_{23}\otimes V_{\sqrt6\mathbb Z}\otimes V_{\sqrt{138}\mathbb Z}$"),
    454: ("O", r"proved as $\Com(A_{1,8},X)$ with $X=\Ex_{\mathbb Z_2}(E_{7,1}\otimes A_{1,5})$"),
    504: ("S", r"extension of $V_{\sqrt4\mathbb Z}\otimes{}$(\cand{510})"),
    511: ("S", r"extension of $V_{\sqrt4\mathbb Z}\otimes{}$(\cand{516})"),
    513: ("S", r"extension of $A_{3,1}\otimes{}$(\cand{516})"),
    520: ("S", r"extension of $D_{4,1}\otimes{}$(\cand{516})"),
    549: ("O", r"commutant in the algebra of \cand{78}"),
    376: ("O", r"commutant in the algebra of \cand{78}"),
    578: ("S", r"extension of $\mathcal M(6,5)_D\otimes G$, with $G$ glued from $A_{2,4}$ and $\mathcal M(14,13)_D$"),
    579: ("S", r"simple-current extension of $A_{1,3}\otimes V_{\sqrt{66}\mathbb Z}\otimes\mathrm{PF}_{11}\otimes A_{2,1}$"),
    584: ("S", r"proved as the algebra glued from $\mathcal M(5,4)$ and $\mathcal M(13,12)_{E_6}$"),
}


def detail(spec):
    """What the name leaves out: rank and determinant of the lattice of an orbifold; the factors of a gluing."""
    if spec["kind"] in ("vl_plus", "lattice_orbifold"):
        return rf"lattice of rank ${len(spec['gram'])}$, determinant ${det(spec['gram'])}$"
    return ""


# identified candidates whose construction is not given as a specification: {index: (family, description, marks)}
PENDING = {}


def inline(x):
    x = Fraction(x)
    return str(x) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def det(gram):
    m = [[Fraction(x) for x in row] for row in gram]
    n, d = len(m), Fraction(1)
    for i in range(n):
        p = next(r for r in range(i, n) if m[r][i] != 0)
        if p != i:
            m[i], m[p] = m[p], m[i]
            d = -d
        d *= m[i][i]
        for r in range(i + 1, n):
            f = m[r][i] / m[i][i]
            m[r] = [a - f * b for a, b in zip(m[r], m[i])]
    return d


SECTION = {"T": "sec:clcurrent", "L": "sec:cllattice", "G": "sec:clgluing", "R": "sec:clreduction", "O": "sec:clorbifold",
           "S": "sec:clexplicit"}
HYPLABEL = {"commutant": r"\ref{hyp:commutant}", "mtc": r"\ref{hyp:mtc}"}
# gluing: hosts of central charge 24 have their own section, the two candidates with two VOAs their own subsection
HOSTS24 = set(host24.CANDIDATES)          # 38, 160, 161, 219, 249, 252, 253, 291, 295, 309, 312, 313, 314, 370
TWO = {364, 550}


def classification():
    """{candidate: entry of the column 'cl.'} from data/classifications.json: the subsection of the classification argument,
    '(2)' for a candidate with two VOAs, and the hypotheses used (by number); 'le 1' in front when the
    construction of the identification is pending (at most one VOA); '--' for a candidate identified but not classified."""
    doc = json.load(open(os.path.join(ROOT, "data", "classifications.json")))
    out = {}
    for e in doc["classifications"]:
        if e["status"] != "classified":
            out[e["index"]] = "--"
            continue
        i = e["index"]
        sec = "sec:clgluing24" if i in HOSTS24 else "sec:cltwo" if i in TWO else SECTION[e["method"]]
        txt = r"\S\ref{%s}" % sec
        if e["n_voas"] != 1:
            txt += f" ({e['n_voas']})"
        hs = e["hypotheses"] + [h for h in e.get("existence_hypotheses", []) if h not in e["hypotheses"]]   # the count and the existence of the others
        txt += (": " + ", ".join(HYPLABEL[h] for h in hs)) if hs else ""
        if e.get("pending"):
            txt = r"$\le1$, " + txt
        out[e["index"]] = txt
    return out


CLASS = classification()


def row(index, fam, note, marks):
    c = data.candidate(index)
    construction = rf"\voaname{{{index}}}" + (f"; {note}" if note else "")
    return (rf"\rule{{0pt}}{{2.6ex}}\cand{{{index}}} & \texttt{{{c['atlas_id']}}} & ${inline(c['c'])}$ & {fam} & "
            rf"{construction} & {', '.join(marks)} & {CLASS[index]} \\")


def lattices():
    """The Gram matrices of the lattices Lambda_n that occur in names."""
    out = [r"\noindent"]
    for n, v in NAMES.items():
        if "gram" in v:
            rows = r"\\".join("&".join(map(str, r)) for r in v["gram"])
            out.append(rf"\mbox{{$\Lambda_{{{n}}}\colon\left(\begin{{smallmatrix}}{rows}\end{{smallmatrix}}\right)$}}\hspace{{1.2em plus 1em}}\rule[-7ex]{{0pt}}{{15ex}}%")
    return "\n".join(out + [r"\par"])


def main():
    rows = {}
    for e in identify.identifications():
        if e["kind"] == "product" and len({FAMILY[f["kind"]] for f in e["spec"]["factors"] if f["kind"] in FAMILY
                                           and f["kind"] not in ("sce", "catalogue")} | {"S"}) > 1 or e["index"] == 248:
            fam = "M"
        else:
            fam = FAMILY.get(e["kind"], "S")
        marks = [HYP[h] for h in identify.conditions(e["index"])]
        construction = detail(e["spec"])
        if e["index"] in OVERRIDE:
            fam, construction = OVERRIDE[e["index"]]
        rows[e["index"]] = row(e["index"], fam, construction, marks)
    for index, (fam, text, marks) in PENDING.items():
        rows[index] = row(index, fam, text, marks)
    lines = ["% generated by scripts/make_identification_table.py from data/identifications.json; do not edit by hand",
             r"\begin{longtable}{@{}r l l c >{\raggedright\arraybackslash}p{7.48cm} l l@{}}",
             r"\toprule No. & datum & $c$ & family & algebra & hypotheses & uniqueness \\ \midrule \endhead",
             r"\bottomrule \endfoot"] + [rows[i] for i in sorted(rows)] + [r"\end{longtable}"]
    out = splice("identifications", "\n".join(lines))
    splice("lattices", lattices())
    print(len(rows), "rows ->", out)
    import collections
    print(collections.Counter(r.split(" & ")[3] for r in rows.values()))


if __name__ == "__main__":
    main()
