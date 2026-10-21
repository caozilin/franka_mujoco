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


def gradient_compatibility_source(converted):
    old = ('in zip(\n                self.layer_transformations,\n'
           '                self.layer_inds,\n                self.layer_remaining_inds,\n'
           '                self.layer_output_dims)[::-1]:')
    new = old.replace('in zip(', 'in list(zip(').replace(')[::-1]:', '))[::-1]:')
    if converted.count(old) != 1:
        raise ValueError('Unexpected author transformer gradient source')
    return converted.replace(old,new)


def prepare_gradient_cache(cache: Path, baseline: Path = DEFAULT_CACHE):
    """Offline, hash-verified equivalent port; keep the prior cache immutable."""
    cache,baseline = cache.resolve(),baseline.resolve()
    if cache==baseline or cache==DEFAULT_CACHE.resolve():
        raise ValueError('Gradient compatibility requires a separate cache')
    metadata = json.loads((baseline/'provenance.json').read_text())
    if metadata['commit']!=COMMIT:
        raise ValueError('Unexpected baseline author commit')
    for rel,hashes in metadata['files'].items():
        if hashlib.sha256((baseline/'python3'/rel).read_bytes()).hexdigest()!=hashes['python3']:
            raise ValueError('Changed baseline author implementation')
    rel = 'spearmint/transformations/transformer.py'
    converted = gradient_compatibility_source((baseline/'python3'/rel).read_text())
    metadata['files'][rel]['python3'] = hashlib.sha256(converted.encode()).hexdigest()
    metadata['compatibility_changes'].append('list(zip(...))[::-1] preserves Python 2 zip slicing in transformer backward pass')
    metadata['baseline_provenance_sha256'] = hashlib.sha256((baseline/'provenance.json').read_bytes()).hexdigest()
    if (cache/'provenance.json').exists():
        if json.loads((cache/'provenance.json').read_text())!=metadata:
            raise ValueError('Changed existing gradient cache provenance')
        for file,hashes in metadata['files'].items():
            if hashlib.sha256((cache/'python3'/file).read_bytes()).hexdigest()!=hashes['python3']:
                raise ValueError('Changed existing gradient cache implementation')
    else:
        shutil.copytree(baseline/'python3',cache/'python3',dirs_exist_ok=True)
        (cache/'python3'/rel).write_text(converted)
        (cache/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(cache/'python3')
    return cache/'python3'


def prepare(cache: Path, source: Path | None = None, *, gradient_python3_fix: bool = False):
    cache = cache.resolve()
    if gradient_python3_fix and cache == DEFAULT_CACHE.resolve():
        raise ValueError('Use a separate cache for the optional gradient compatibility port')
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
        if gradient_python3_fix and rel.as_posix().endswith('transformations/transformer.py'):
            converted = gradient_compatibility_source(converted)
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
    if gradient_python3_fix:
        metadata['compatibility_changes'].append('list(zip(...))[::-1] preserves Python 2 zip slicing in transformer backward pass')
    (cache / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(dest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--source", type=Path)
    p.add_argument('--gradient-python3-fix', action='store_true')
    p.add_argument('--gradient-from-cache', type=Path)
    a = p.parse_args()
    if a.gradient_from_cache is not None:
        prepare_gradient_cache(a.cache,a.gradient_from_cache)
    else:
        prepare(a.cache, a.source, gradient_python3_fix=a.gradient_python3_fix)
