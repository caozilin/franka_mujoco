"""Fetch a pinned author implementation; mechanically port it in an ignored cache.

Spearmint's academic license is retained. This repository does not redistribute
its source. Read the upstream LICENSE before using the downloaded implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess

COMMIT = "990d27d4477bbc9b0d5cfb2c950fc387decf6ea2"
DEFAULT_CACHE = Path("analysis_results/spearmint_reference")


def prepare(cache: Path, source: Path | None = None):
    cache = cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    import fissix
    fissix.CACHE_DIR = cache / "fissix_grammar"
    from fissix import refactor
    source = source or cache / "upstream"
    if not source.exists():
        subprocess.run(["git", "clone", "https://github.com/HIPS/Spearmint.git", str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", COMMIT], check=True)
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT or subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True):
        raise ValueError("Expected a clean author checkout at the pinned commit")
    dest = cache / "python3"
    fixer = refactor.RefactoringTool(refactor.get_fixers_from_package("fissix.fixes"))
    hashes = {}
    for src in sorted((source / "spearmint").rglob("*.py")):
        rel = src.relative_to(source)
        original = src.read_text()
        converted = str(fixer.refactor_string(original + "\n", str(src)))
        # weave was removed from SciPy; kernel/linalg already have NumPy fallbacks.
        converted = converted.replace("import scipy.weave", "# scipy.weave unavailable; use author's NumPy fallback")
        # Python's salted hash must not determine classifier warm-start identities.
        if rel.as_posix().endswith("models/gp_classifier.py"):
            converted = converted.replace("import sys", "import sys\nimport hashlib")
            converted = converted.replace("str(hash(self._inputs[i].tostring()))",
                                          "hashlib.sha256(self._inputs[i].tobytes()).hexdigest()")
        converted = converted.replace(".tostring()", ".tobytes()")
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(converted)
        hashes[str(rel)] = {"upstream": hashlib.sha256(original.encode()).hexdigest(),
                            "python3": hashlib.sha256(converted.encode()).hexdigest()}
    for name in ("LICENSE", "README.md"):
        if (source / name).exists():
            shutil.copy2(source / name, dest / name)
    metadata = {"repository": "https://github.com/HIPS/Spearmint", "commit": COMMIT,
        "fissix": importlib.metadata.version("fissix"), "files": hashes,
        "compatibility_changes": ["fissix Python 2 to 3 syntax/stdlib conversion",
            "NumPy removed ndarray.tostring alias replaced with equivalent tobytes",
            "removed obsolete scipy.weave imports; existing author NumPy fallbacks retained",
            "SHA256 rather than salted Python hash for latent warm-start keys"],
        "algorithm_changes": [], "license": "Upstream academic/noncommercial license; no source redistribution"}
    (cache / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(dest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    prepare(a.cache, a.source)
