"""Regression tests for the CI and release changelog checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.check_versions import ROS_MANIFESTS, check


class ChangelogTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "VERSION").write_text("0.1.0\n")
        (self.root / "Cargo.toml").write_text('[package]\nversion = "0.1.0"\n')
        for manifest in ROS_MANIFESTS:
            path = self.root / manifest
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("<package><version>0.1.0</version></package>")

    def heading(self, title):
        (self.root / "CHANGELOG.rst").write_text(f"{title}\n{'-' * len(title)}\n")

    def test_calendar_dates(self):
        for release in (None, "0.1.0"):
            with self.subTest(release=release):
                self.heading("0.1.0 (2024-02-29)")
                self.assertEqual(check(self.root, release), [])
                for invalid in ("2026-02-29", "2026-02-31", "2026-13-01", "2026-2-01"):
                    self.heading(f"0.1.0 ({invalid})")
                    self.assertTrue(check(self.root, release), invalid)

    def test_forthcoming_only_between_releases(self):
        self.heading("Forthcoming")
        self.assertEqual(check(self.root, None), [])
        self.assertTrue(check(self.root, "0.1.0"))

    def test_wrong_heading_version(self):
        self.heading("0.2.0 (2026-12-15)")
        self.assertTrue(check(self.root, "0.1.0"))
