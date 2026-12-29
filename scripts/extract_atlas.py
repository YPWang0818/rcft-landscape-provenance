"""Copy the input of stage A out of the Anyon Atlas download: the bosonic records of rank 1..12.

The Atlas (arXiv:2610.25439) is distributed as one zip of JSON files, one per kind and rank, with every modular datum in
exact cyclotomic form.  Stage A starts from its bosonic files of rank 1 to 12.  This script copies those twelve members,
byte for byte, into data/atlas/ (gzip-compressed) and records where they came from in data/atlas/SOURCE.json: the
sha256 of the download and of every member, so that anyone with the same download can check that the repository holds
exactly its content.

    python scripts/extract_atlas.py PATH/anyonatlas-full-exact-json.zip
"""
import gzip
import hashlib
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "atlas")
RANKS = range(1, 13)
CITATION = "The Anyon Atlas, arXiv:2610.25439; Learning the Anyon Atlas, arXiv:2611.24752; cite record ids (e.g. B11-00119)"


def member(rank):
    return f"bosonic/anyonatlas-bosonic-rank-{rank:02d}-exact.json"


def local_name(rank):
    return f"bosonic-rank-{rank:02d}-exact.json.gz"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(zip_path):
    os.makedirs(OUT, exist_ok=True)
    z = zipfile.ZipFile(zip_path)
    members = []
    generated = None
    for r in RANKS:
        raw = z.read(member(r))
        doc = json.loads(raw)
        generated = generated or doc.get("generatedAt")
        with gzip.GzipFile(os.path.join(OUT, local_name(r)), "wb", mtime=0) as f:
            f.write(raw)
        members.append({"rank": r, "member": member(r), "file": local_name(r), "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(), "records": len(doc["records"])})
        print(f"rank {r:2d}: {len(doc['records']):5d} records, {len(raw):9d} bytes")
    source = {
        "description": "The bosonic records of rank 1..12 of the Anyon Atlas download, copied byte for byte (gzip-compressed). "
                       "sha256 is that of the uncompressed member.",
        "citation": CITATION,
        "download": {"file": os.path.basename(zip_path), "bytes": os.path.getsize(zip_path), "sha256": sha256_file(zip_path),
                     "generatedAt": generated},
        "members": members,
    }
    with open(os.path.join(OUT, "SOURCE.json"), "w") as f:
        json.dump(source, f, indent=1)
        f.write("\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
