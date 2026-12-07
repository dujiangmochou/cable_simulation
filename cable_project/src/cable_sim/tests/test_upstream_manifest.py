# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check explicit local additions without weakening the pinned source audit."""

import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestUpstreamManifest(unittest.TestCase):
    def setUp(self):
        """Create a tiny pinned tree and a reviewed local-test registration."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "src/newton"
        self.source.mkdir(parents=True)
        (self.source / "base.py").write_text("original\n")
        evidence = self.root / "src/cable_sim/tests/test_probe.py"
        evidence.parent.mkdir(parents=True)
        evidence.write_text("# evidence fixture\n")
        self.manifest = {
            "commit": "pinned",
            "source_directory": "src/newton",
            "files": {"base.py": self.digest(self.source / "base.py")},
        }
        self.patches = {"upstream_commit": "pinned", "files": {}, "added_files": {}}
        spec = importlib.util.spec_from_file_location(
            "_cable_manifest_test", Path(__file__).resolve().parents[3] / "scripts/check_newton_upstream.py"
        )
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    @staticmethod
    def digest(path):
        """Hash the actual file contents used by the checker."""
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def check(self):
        """Run the real CLI entry against this isolated source tree."""
        (self.root / "NEWTON_UPSTREAM.json").write_text(json.dumps(self.manifest))
        (self.root / "NEWTON_LOCAL_PATCHES.json").write_text(json.dumps(self.patches))
        with patch.object(self.module, "__file__", str(self.root / "scripts/check_newton_upstream.py")):
            with contextlib.redirect_stdout(io.StringIO()):
                self.module.main()

    def add_test(self):
        """Register exactly one existing local test with evidence."""
        path = self.source / "tests/test_local.py"
        path.parent.mkdir()
        path.write_text("# reviewed local test\n")
        self.patches["added_files"]["tests/test_local.py"] = {
            "sha256": self.digest(path),
            "reason": "Exercise a reviewed local patch.",
            "tests": ["src/cable_sim/tests/test_probe.py"],
        }
        return path

    def test_registered_addition_remains_content_checked(self):
        """Accept a declared test and reject edits or deletion after registration."""
        path = self.add_test()
        self.check()
        path.write_text("# unreviewed edit\n")
        with self.assertRaisesRegex(SystemExit, "Modified local addition"):
            self.check()
        path.unlink()
        with self.assertRaisesRegex(SystemExit, "Missing local addition"):
            self.check()

    def test_registration_cannot_hide_unknown_files_or_an_upstream_edit(self):
        """Reject unregistered files and preserve upstream hashes after additions."""
        self.add_test()
        self.check()
        unknown = self.source / "tests/test_unknown.py"
        unknown.write_text("# unknown\n")
        with self.assertRaisesRegex(SystemExit, "Unexpected upstream file"):
            self.check()
        unknown.unlink()
        (self.source / "base.py").write_text("unregistered change\n")
        with self.assertRaisesRegex(SystemExit, "Modified upstream file"):
            self.check()

    def test_reviewed_patch_retains_the_exact_upstream_base(self):
        """Reject a patch registered against a different original file hash."""
        self.patches["files"]["base.py"] = {
            "sha256": self.digest(self.source / "base.py"),
            "upstream_sha256": "0" * 64,
            "reason": "Test base validation.",
            "tests": ["src/cable_sim/tests/test_probe.py"],
        }
        with self.assertRaisesRegex(SystemExit, "unknown upstream base"):
            self.check()

    def test_addition_must_not_shadow_a_pinned_file(self):
        """Prevent additions from replacing a pinned file's original identity."""
        self.add_test()
        self.patches["added_files"]["base.py"] = self.patches["added_files"]["tests/test_local.py"]
        with self.assertRaisesRegex(SystemExit, "overlaps pinned"):
            self.check()
