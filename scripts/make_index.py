"""INDEX.md: what is certified, candidate by candidate, from the data files (python scripts/make_index.py; --check: compare only)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from voaclass import identify  # noqa: E402

KIND = {"sce": "simple-current extension of ", "vl_plus": "fixed points `V_L^+` of a lattice algebra", "coset": "commutant (coset)",
        "explicit": "explicit construction", "lattice_orbifold": "orbifold of a lattice algebra", "e8_commutant": "commutant in the `E_8` lattice algebra",
        "e8_s3": "`S_3` orbifold in the `E_8` lattice algebra", "lattice_s3": "`S_3` orbifold of a lattice algebra", "product": "tensor product"}
TEST = {"sec:branching": "lattice rank or branching", "sec:globaldim": "global dimension", "sec:fourth": "fourth moment",
        "sec:residue": "commutant residue test"}
SHORT = {"completeness of the Atlas": "atlas", "commutant hypothesis": "commutant"}
# exotic candidates: where the algebra is constructed, the hypotheses and preprints it rests on, how the long computations are shipped
HERE, MIXED, ORIG = "records computed here", "records partly from the original computation", "records from the original computation"
EXOTIC = {
    163: ("in the lattice algebra of a glued lattice of rank 8", "atlas, ex-unitary", MIXED),
    269: ("in `V_(E7+A1)`", "atlas, ex-unitary", MIXED),
    297: ("in `V_A6`", "atlas, ex-unitary", HERE),
    298: ("in `V_A6`", "atlas, ex-unitary; a preprint with an AI-generated proof", MIXED),
    333: ("in `V_A5`", "atlas, ex-unitary", HERE),
    341: ("in `V_E8 x V_E8`", "atlas", MIXED),
    359: ("in `V_E8 x V_E8`", "atlas, ex359", MIXED),
    360: ("in `V_E8 x V_E8`, partner of No. 359", "atlas, commutant, ex359", MIXED),
    366: ("algebras of the literature (at least two)", "ex-unitary", "cited"),
    399: ("in the lattice algebra of a glued lattice of rank 8", "atlas, ex-unitary", MIXED),
    400: ("`Z_2` orbifold of No. 399", "atlas, ex-unitary", MIXED),
    401: ("in `V_A8`", "atlas, ex-unitary", MIXED),
}

HEAD = """# What is certified

<!-- written by scripts/make_index.py; do not edit by hand -->

The result: a vertex operator algebra (unitary, strongly rational, all modules unitary) with central charge `1 < c <= 8` whose modular
data are among those of rank at most 12 in the Anyon Atlas has the characters of one of **{n} candidates**; {ne} of them do not occur, the
other {no} do. This page says, for every candidate, what is proved,
how it is checked and what it assumes. The files behind it are listed in [doc/certificates.md](doc/certificates.md), the argument in
the paper (`paper/`), what it takes on trust in [doc/trust-base.md](doc/trust-base.md).

| Part | Candidates | Result | How it is certified | Command |
|---|---|---|---|---|
| Candidate list | {n} | no other character vector is possible | exact and ball arithmetic; certificates for the vectors ruled out | `python -m voaclass.stage_a.certified --jobs 3` (about 2 h) |
| Exclusions | {ne} | no such algebra exists | recomputed on demand, exact or ball arithmetic; no hypothesis | `python -m voaclass` |
| Classified | {nc} | the number of algebras, up to isomorphism, is the one stated | construction and uniqueness recomputed on demand | `python -m voaclass --identifications`, `python -m voaclass.classify all` |
| Identified | {ni} | an algebra exists; the list may be incomplete | construction recomputed on demand | `python -m voaclass --identifications` |
| Exotic | {nx} | an algebra exists; the list may be incomplete | light steps recomputed; long ones read from shipped records and checked for consistency, recomputed with `--mode full` where the program is included | `python -m voaclass.exotic <n>` |

Two checks on the categories of the exotic candidates (Section "The ambient lattice") run with them, computed in every mode: the
ambient lattices of Nos. 163 and 399 are alone in their genus (stage `genus`: one class, `|O(Lambda)|` = 5806080 and 645120, mass
of the genus = `1/|O(Lambda)|`), and the data of Nos. 341, 359 and 360 are completely anisotropic (stage `anisotropy`,
`voaclass/exotic/condensable.py`: every candidate condensable algebra is refuted by a negative entry of `S b_A`, with the controls
`B10-00224` and `B12-00281`).  The long computations behind the exotic candidates are listed with their records in
[doc/certificates.md](doc/certificates.md), among them No. 359, stage `blocks` (every block of
`V_(Gamma_P)` of weight `<= 5`, 4701 blocks: the images of the sector bases are killed by `T`, independent and as many as the
table says, 16, 89, 640, 3549, 17342; dense nullity on the 4331 blocks of at most 3000 states).

## What is not certified

- **Not a formal proof.** The arguments of the text and the theorems quoted from the literature are not checked by a computer.
- **A record is weaker than a certificate.** The default check of an exotic candidate does not repeat its long computations.
- **Hypotheses.** They are assumed, and each candidate names those it uses:

| Name | Statement | Candidates |
|---|---|---|
| atlas | the Anyon Atlas lists the data of all modular categories of rank at most 12 with positive quantum dimensions | {h_atlas} |
| commutant | certain commutants are `C_2`-cofinite | {h_commutant} |
| mtc | the datum `B09-00143` determines its modular category | {h_mtc} |
| ex-unitary | an algebra with the characters of the candidate has only unitary simple modules | {h_unitary} |
| ex359 | modulo the prime ideal above 2097097 only: the kernels found by a randomised method on the blocks of `V_(Gamma_P)` with more than 2000 states (weights 4, 5) and on the sector spaces with more than 3000 states (with the 21 of weight 7) are the true kernels, and the vectors found span them | {h_362} |

- **Preprints.** Part III uses preprints, one of them (No. 298) with an AI-generated proof; the text marks where.

## Candidate by candidate

*Algebras*: the number up to isomorphism; "at least" where the list is not proved complete. *Existence*, *uniqueness*: the hypotheses
used by each half ("-": none).

| No. | Datum | c | dim V_1 | Result | Algebras | By | Existence | Uniqueness |
|---|---|---|---|---|---|---|---|---|
"""


def load(name):
    with open(os.path.join(ROOT, "data", name), encoding="utf-8") as f:
        return json.load(f)


def text():
    cands = load("candidates.json")["candidates"]
    excl = {int(k): v for k, v in load("exclusions.json")["excluded"].items() if k.isdigit()}     # the named vectors are not rows
    ident = {i["index"]: i for i in load("identifications.json")["identifications"]}
    cl = load("classifications.json")
    groups = cl["method_groups"]
    cls = {x["index"]: x for x in cl["classifications"]}
    rows, use = [], {h: set() for h in ("atlas", "commutant", "mtc", "ex-unitary", "ex359")}
    for x in cands:
        n = int(x["index"])
        head = f"| {n} | `{x['atlas_id']}` | {x['c']} | {x['n_1']} |"
        assert (n in excl) + (n in ident) + (n in EXOTIC) == 1 and (n in cls) == (n in ident), n
        if n in excl:
            rows.append(f"{head} excluded | 0 | {TEST[excl[n]]} | - | - |")
            continue
        if n in EXOTIC:
            how, hyp, rec = EXOTIC[n]
            rows.append(f"{head} exotic | at least {2 if n == 366 else 1} | {how}; {rec} | {hyp} | open |")
            for h in use:
                if h in hyp.split(";")[0].split(", "):
                    use[h].add(n)
            continue
        a = [SHORT[h] for h in identify.conditions(n)]
        a += [h for h in cls[n].get("existence_hypotheses", []) if h not in a]     # the existence of the further VOAs (369, 564)
        b = cls[n].get("hypotheses", [])
        for h in a + b:
            use[h].add(n)
        kind, blocks = ident[n]["kind"], " x ".join(f"`{b}`" for b in ident[n]["spec"].get("blocks", ()))
        d = ident[n]["description"] or (blocks if kind == "sce" and not ident[n]["spec"]["generators"] else KIND[kind] + (blocks if kind == "sce" else ""))
        d = d.replace("|", "\\|")
        done = cls[n]["status"] == "classified"
        rows.append(f"{head} {cls[n]['status']} | {cls[n]['n_voas'] if done else 'at least 1'} | {d}"
                    f"{'; ' + groups[cls[n]['method']] if done else ''} | {', '.join(a) or '-'} | {(', '.join(b) or '-') if done else 'open'} |")

    def names(s):
        s = sorted(s)
        return f"{len(s)} candidates" if len(s) > 24 else ", ".join(map(str, s))
    nc = sum(v["status"] == "classified" for v in cls.values())
    return HEAD.format(n=len(cands), no=len(cands) - len(excl), ne=len(excl), nc=nc, ni=len(cls) - nc, nx=len(EXOTIC), h_atlas=names(use["atlas"]),
                       h_commutant=names(use["commutant"]), h_mtc=names(use["mtc"]), h_unitary=names(use["ex-unitary"]),
                       h_362=names(use["ex359"])) + "\n".join(rows) + "\n"


if __name__ == "__main__":
    path = os.path.join(ROOT, "INDEX.md")
    if "--check" in sys.argv:
        with open(path, encoding="utf-8") as f:
            sys.exit(f.read() != text())
    with open(path, "w", encoding="utf-8") as f:
        f.write(text())
