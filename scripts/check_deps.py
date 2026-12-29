"""Check every dependency of the repository (`make check-deps`): the Python packages, the C programs that `make` builds, and
Singular.  Prints one line per item and exits with status 1 when something is missing."""
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PACKAGES = {"numpy": None, "scipy": None, "sympy": None, "mpmath": None, "flint": (0, 9), "pytest": None}
BUILD = ["c1_q", "c298_bound", "c298_cert", "c298_gap", "c298_zhu", "channel_q", "l1inv_q", "libcolnorm.so", "libffva.so",
         "liblvoa.so", "libmodp.so", "libranks.so", "nilp_q", "oddtop_q", "sg_q", "tau_cert", "tau_modp", "tau_resid",
         "vacuum_q", "zhu_q"]
OTHER = ["c-src/residue/hejhal_real", "c-src/vvmf/vvmf_solve", "c-src/vvmf/vvmf_hejhal"]


def main():
    bad = []
    print(f"python {sys.version.split()[0]} ({sys.executable})")
    for name, minimum in PACKAGES.items():
        try:
            m = importlib.import_module(name)
            v = getattr(m, "__version__", "?")
            ok = minimum is None or tuple(int(x) for x in v.split(".")[:2]) >= minimum
            print(f"  {'ok ' if ok else 'OLD'} {name} {v}")
            if not ok:
                bad.append(f"{name} >= {'.'.join(map(str, minimum))}")
        except ImportError:
            print(f"  MISSING {name}")
            bad.append(name)
    for rel in [f"c-src/build/{b}" for b in BUILD] + OTHER:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print(f"  MISSING {rel} (run make)")
            bad.append(rel)
    if not any(b.startswith("c-src") for b in bad):
        print(f"  ok  the C programs ({len(BUILD) + len(OTHER)})")
    from voaclass.tools import singular, singular_version
    try:
        exe = singular()
        print(f"  ok  Singular {'.'.join(map(str, singular_version(exe)))} ({exe})")
    except RuntimeError as e:
        print(f"  MISSING {e}")
        bad.append("Singular")
    print("all dependencies present" if not bad else f"missing: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
