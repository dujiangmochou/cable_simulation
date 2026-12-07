# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify pinned Newton files, reviewed local patches and explicit additions."""

import hashlib
import json
from pathlib import Path


def main() -> None:
    """Check file contents, missing files, and unexpected additions against the manifest."""
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "NEWTON_UPSTREAM.json").read_text())
    source = root / manifest["source_directory"]
    expected = manifest["files"]
    patch_path = root / "NEWTON_LOCAL_PATCHES.json"
    patches = json.loads(patch_path.read_text()) if patch_path.exists() else {"files": {}}
    local = patches["files"]
    added = patches.get("added_files", {})
    if (local or added) and patches["upstream_commit"] != manifest["commit"]:
        raise SystemExit("Local patches target a different upstream commit.")
    for name, record in local.items():
        if name not in expected or record["upstream_sha256"] != expected[name]:
            raise SystemExit(f"Local patch has an unknown upstream base: {name}")
    for name in added:
        if name in expected:
            raise SystemExit(f"Local addition overlaps pinned file: {name}")
    for name, record in {**local, **added}.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise SystemExit(f"Invalid local registration path: {name}")
        if not record.get("reason") or not record.get("tests"):
            raise SystemExit(f"Local registration requires a reason and test evidence: {name}")
        if any(not (root / test).is_file() for test in record["tests"]):
            raise SystemExit(f"Local registration references missing test evidence: {name}")
    actual = {
        path.relative_to(source).as_posix(): path
        for path in source.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    problems = []
    for name, digest in expected.items():
        path = actual.get(name)
        if path is None:
            problems.append(f"Missing upstream file: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != local.get(name, {}).get("sha256", digest):
            problems.append(f"Modified upstream file: {name}")
    for name, record in added.items():
        path = actual.get(name)
        if path is None:
            problems.append(f"Missing local addition: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            problems.append(f"Modified local addition: {name}")
    for name in sorted(actual.keys() - expected.keys() - added.keys()):
        problems.append(f"Unexpected upstream file: {name}")
    if problems:
        raise SystemExit("\n".join(problems))
    print(
        f"Newton source verified: {len(expected) - len(local)} unchanged files at "
        f"{manifest['commit']}, {len(local)} reviewed local patches; explicit local additions: {len(added)}."
    )


if __name__ == "__main__":
    main()
