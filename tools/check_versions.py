"""Check that every version number in the repository matches VERSION.

    python3 tools/check_versions.py                  # on any commit (CI)
    python3 tools/check_versions.py --release 0.1.0  # before tagging v0.1.0

Checks Cargo.toml, both ROS package manifests and the newest CHANGELOG.rst
heading against VERSION. The newest heading may be "Forthcoming" between
releases; with --release it must read "<version> (YYYY-MM-DD)", and VERSION
must equal the version given. --root checks another checkout (the pre-push
hook passes the files of the tagged commit). Runs on Python 3.9 and later.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

ROS_MANIFESTS = ("package.xml", "examples/ros2/vegam_ros_example/package.xml")


def changelog_heading(text: str) -> str | None:
    """Return the first reStructuredText section title underlined with dashes."""
    lines = text.splitlines()
    for title, underline in zip(lines, lines[1:]):  # noqa: B905 (runs on Python 3.9)
        if title.strip() and re.fullmatch(r"-{3,}", underline.strip()):
            return title.strip()
    return None


def cargo_version(text: str) -> str | None:
    """Return the version of the [package] section (no tomllib before Python 3.11)."""
    section = re.search(r"(?ms)^\[package\]\s*$(.*?)(?:^\[|\Z)", text)
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', section.group(1)) if section else None
    return match.group(1) if match else None


def check(root: Path, release: str | None) -> list[str]:
    errors = []
    version = (root / "VERSION").read_text().strip()
    if release is not None and release != version:
        errors.append(f"VERSION has {version!r}, but the release is {release!r}")

    cargo = cargo_version((root / "Cargo.toml").read_text())
    if cargo != version:
        errors.append(f"Cargo.toml has version {cargo!r}, expected {version!r}")

    for manifest in ROS_MANIFESTS:
        actual = ElementTree.parse(root / manifest).findtext("version")
        if actual != version:
            errors.append(f"{manifest} has version {actual!r}, expected {version!r}")

    heading = changelog_heading((root / "CHANGELOG.rst").read_text())
    dated = re.fullmatch(r"(\S+) \((\d{4}-\d{2}-\d{2})\)", heading or "")
    if dated:
        if dated.group(1) != version:
            errors.append(f"CHANGELOG.rst starts with {heading!r}, expected version {version!r}")
        try:
            date.fromisoformat(dated.group(2))
        except ValueError:
            errors.append(f"CHANGELOG.rst has an invalid date {dated.group(2)!r}")
    elif release is not None or heading != "Forthcoming":
        expected = f"'{version} (YYYY-MM-DD)'" + ("" if release is not None else " or 'Forthcoming'")
        errors.append(f"CHANGELOG.rst starts with {heading!r}, expected {expected}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", metavar="VERSION", help="the version about to be tagged (without the v)")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    release = args.release.removeprefix("v") if args.release else None
    errors = check(args.root, release)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        sys.exit(1)
    version = (args.root / "VERSION").read_text().strip()
    print(f"All version numbers are {version}" + (" and the changelog is dated" if release else ""))


if __name__ == "__main__":
    main()
