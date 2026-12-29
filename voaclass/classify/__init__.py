"""The classification of the 574 identified standard candidates (paper, Section "Classification"): for each, the number of
vertex operator algebras (unitary, strongly rational, of CFT type) with its characters on its modular datum, the method
group of the argument and the hypotheses it rests on.

    classify(index)            -> {"candidate", "status", "method", "n_voas", "hypotheses", "pending", "details", "seconds"}
    recorded(index)            -> the entry of data/classifications.json
    candidates(method=None)    -> the candidate numbers of data/classifications.json (all, or those of one method group)
    hypotheses(index, method)  -> the hypotheses of a classification by `method` (tables below; reductions inherit)
    pending(index)             -> is the construction of the identification still to be computed (mark P)?
    compare(result)            -> the fields of a result that differ from data/classifications.json
    python -m voaclass.classify [all | T | n ...] [--jobs N] [--json FILE]

Method groups: the group recorded for the candidate in data/classifications.json (the argument of the paper) is tried
first, then the others in the order ORDER; the first that classifies is the method of the candidate.  Several candidates
are classified by more than one argument (for instance No. 278 also by G, No. 235 also by T, Nos. 142, 143, 164 also by O); the paper lists each under its recorded method, and `classify(index, groups=...)` runs any other:

    T   current-algebra theorems A, A', B, B'                                   voaclass.classify.current
    L   lattice genus and orbifolds of lattice VOAs                             voaclass.classify.lattice
    G   gluing principle with a partner on the conjugate datum, hosts of
        central charge 8 and 16                                                 voaclass.classify.gluing
        hosts of central charge 24                                              voaclass.classify.host24
    R   reduction to a classified candidate: boson condensation, semion
        reduction, fermion ladder, tensor splitting, commutant test             voaclass.classify.reduction
    O   orbifold methods: holomorphic extension of a twisted double, inverse
        orbifold                                                                voaclass.classify.orbifold
    S   explicit structure computations                                         voaclass.classify.structure

Hook for the other groups: a family is a module with `classify(index, identified=True) -> {"status": "classified" | "open",
"n_voas", "why", ...}`, listed in FAMILIES under its group; several modules may serve one group (for instance the gluing
with hosts of central charge 8 and 16 and the one with hosts of central charge 24, both under G).  A group without a module
is skipped; a candidate that no listed family classifies is returned with status "open" and method None.

Hypotheses (paper, Section "Classification"):
    commutant  C_2-cofiniteness of the commutant of a strongly rational subalgebra that is its own double commutant (of a
             subalgebra of V, for the partners of Nos. 135, 198, 328, 368 and 369; for the second VOA of Nos. 364 and 550 it is
             a hypothesis of existence only, EXISTENCE, not of the count)
    mtc      the modular datum determines the modular tensor category; recorded only for a datum without a certificate of
             voaclass.gluing.category (B09-00143, No. 217), for the others it is the theorem of the section on gluing
A classification by group g rests on BASE[g], unless the candidate has its own list in SPECIFIC; a reduction (TARGET) adds
the hypotheses of the candidate it reduces to.
"""
import importlib
import time

from .. import data

ORDER = "TLGROS"
GROUPS = {"T": "current-algebra theorems (Theorems A, A', B, B')",
          "L": "lattice genus and orbifolds of lattice vertex operator algebras",
          "G": "gluing principle with a partner on the conjugate datum",
          "R": "reduction to a classified candidate",
          "O": "orbifold methods",
          "S": "explicit structure computations"}

# group -> the modules that implement it (each with classify(index, identified=True)); the ports of L, G, R, O, S add theirs
FAMILIES = {"T": ["voaclass.classify.current"], "L": ["voaclass.classify.lattice"], "G": ["voaclass.classify.host24", "voaclass.classify.gluing"], "R": ["voaclass.classify.reduction"], "O": ["voaclass.classify.orbifold"], "S": ["voaclass.classify.structure"]}

HYPOTHESES = ("commutant", "mtc")
BASE = {"T": [], "L": [], "G": ["mtc"], "R": [], "O": [], "S": []}
SPECIFIC = {**{i: ["mtc"] for i in (78, 375, 376, 549, 578)}, **{i: ["commutant", "mtc"] for i in (135, 198, 306, 309, 328, 368, 369, 579)}, **{i: ["mtc"] for i in (364, 550)},
            454: ["commutant"]}
# reductions (Section "Reduction to a classified candidate"): candidate -> the classified candidate it reduces to
TARGET = {231: 420, 232: 577, 234: 577, 235: 577, 263: 339, 271: 265, 280: 265, 320: 265, 326: 339, 340: 265, 482: 420,
          484: 577, 499: 505, 501: 505, 509: 518, 510: 504, 515: 505, 518: 505, 542: 543,
          285: 34, 372: 77, 374: 78, 448: 40, 459: 76,
          238: 25, 257: 51, 258: 50, 302: 16, 492: 300, 493: 299, 494: 303, 495: 302, 496: 302}


def _entries():
    return {e["index"]: e for e in data._load("classifications.json")["classifications"]}


def recorded(index):
    """The entry of data/classifications.json for candidate `index` (KeyError if it is not one of the 574)."""
    e = _entries().get(index)
    if e is None:
        raise KeyError(f"candidate {index} is not an identified standard candidate (data/classifications.json)")
    return e


def candidates(method=None):
    """The candidate numbers of data/classifications.json; with `method`, those whose recorded method group is it."""
    return [i for i, e in sorted(_entries().items()) if method is None or e.get("method") == method]


def determined(index):
    """Does the modular datum of the candidate determine its category (voaclass.gluing.category)?"""
    from ..gluing import category
    return category.certificate(data.candidate(index)["atlas_id"])["ok"]


# the hypotheses of the EXISTENCE of the further VOAs of a candidate classified with more than one (not of the count "at most"):
# the second VOA of Nos. 364 and 550 is a commutant (Hypothesis commutant); the uniqueness count does not use it
EXISTENCE = {364: ["commutant"], 550: ["commutant"]}


def existence_hypotheses(index):
    """The hypotheses that the existence of the VOAs beyond the first rests on (EXISTENCE; [] for all others)."""
    return list(EXISTENCE.get(index, []))


def hypotheses(index, method, method_of=None):
    """The hypotheses of a classification of `index` by `method`: SPECIFIC[index] if listed, else BASE[method],
    without "mtc" when the datum determines the category; a reduction
    (TARGET) adds those of its target, classified by method_of(target) (default: the recorded method)."""
    method_of = method_of or (lambda i: recorded(i)["method"])
    hs = set(SPECIFIC.get(index, BASE[method]))
    if "mtc" in hs and determined(index):
        hs.discard("mtc")
    if index in TARGET:
        t = TARGET[index]
        hs |= set(hypotheses(t, method_of(t), method_of))
    return sorted(hs, key=HYPOTHESES.index)


def pending(index, _seen=()):
    """Is the construction of the identification of `index` not computed (mark P of Appendix B)?  True when the candidate
    is in the "pending" list of data/identifications.json or its specification refers to a candidate that is (a product
    with a pending factor).  The classification then shows that there is at most one VOA."""
    from .. import identify
    if index in {p["index"] for p in data._load("identifications.json").get("pending", [])}:
        return True
    e = identify.identification(index)
    return bool(e) and any(pending(m, _seen + (index,)) for m in identify.references(e["spec"]) if m not in _seen)


def classify(index, groups=None):
    """
    The classification of candidate `index`: the families of FAMILIES in the order of `groups` until one classifies
    (default: the recorded method group first, then the others in the order ORDER).  Returns {"candidate", "status": "classified" | "open", "method": group or None, "n_voas", "hypotheses",
    "pending", "details": {group: the family's result, for every family tried}, "seconds"}.
    """
    t0 = time.time()
    rec = recorded(index)               # one of the 574 identified candidates: a VOA is known (or its construction pending)
    if groups is None:
        m = rec.get("method") or ""
        groups = m + "".join(g for g in ORDER if g != m)
    details = {}
    for g in groups:
        for mod in FAMILIES.get(g, []):
            res = importlib.import_module(mod).classify(index, identified=True)
            details[g if len(FAMILIES[g]) == 1 else f"{g}:{mod.rsplit('.', 1)[-1]}"] = res
            if res["status"] == "classified":
                return {"candidate": index, "status": "classified", "method": g, "n_voas": res["n_voas"],
                        "hypotheses": res["hypotheses"] if "hypotheses" in res else hypotheses(index, g),
                        "existence_hypotheses": existence_hypotheses(index),
                        "reduces_to": res.get("reduces_to"), "pending": pending(index), "details": details,
                        "seconds": round(time.time() - t0, 2)}
    return {"candidate": index, "status": "open", "method": None, "n_voas": None, "hypotheses": None,
            "pending": pending(index), "details": details, "seconds": round(time.time() - t0, 2)}


def classify_many(indices):
    """classify each index; an exception is returned as status "error" (one failure must not stop the others).  At module
    level so that spawned worker processes can import it (python -m voaclass.classify --jobs N)."""
    out = []
    for i in indices:
        try:
            r = classify(i)
        except Exception as exc:
            r = {"candidate": i, "status": "error", "method": None, "n_voas": None, "hypotheses": None,
                 "pending": None, "details": {}, "error": f"{type(exc).__name__}: {exc}", "seconds": 0.0}
        out.append(r)
    return out


def compare(result):
    """The fields among method, n_voas, hypotheses, pending in which a result of `classify` differs from
    data/classifications.json (empty: agreement)."""
    e = recorded(result["candidate"])
    rec = dict(e, pending=bool(e.get("pending")))          # entries without the key (Nos. 398, 487) are not pending
    return [k for k in ("method", "n_voas", "hypotheses", "existence_hypotheses", "pending", "reduces_to")
            if result.get(k, [] if k == "existence_hypotheses" else None) != rec.get(k, [] if k == "existence_hypotheses" else None)]
