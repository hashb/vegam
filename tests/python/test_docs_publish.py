"""Unit tests for tools/ci/docs_publish.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "tools" / "ci" / "docs_publish.py"
if not SCRIPT_PATH.exists():
    pytest.skip("tools/ci/docs_publish.py is not present in this checkout", allow_module_level=True)

_SPEC = importlib.util.spec_from_file_location("docs_publish", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
docs_publish = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(docs_publish)


class FakeNoSuchKeyError(Exception):
    def __init__(self, key: str) -> None:
        super().__init__(f"NoSuchKey: {key}")
        self.response = {"Error": {"Code": "NoSuchKey"}}


class FakeBody:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


class FakeS3Client:
    def __init__(self, initial: dict[str, bytes] | None = None) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, Any]]] = {}
        self.calls: list[tuple[str, str]] = []
        for key, data in (initial or {}).items():
            self.objects[key] = (data, {"ContentType": "application/octet-stream"})

    def list_objects_v2(self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None) -> dict[str, Any]:
        del Bucket, ContinuationToken
        contents = []
        for key, (data, _meta) in sorted(self.objects.items()):
            if key.startswith(Prefix):
                etag = f'"{hashlib.md5(data).hexdigest()}"'
                contents.append({"Key": key, "ETag": etag, "Size": len(data)})
        return {"Contents": contents, "IsTruncated": False}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        del Bucket
        if Key not in self.objects:
            raise FakeNoSuchKeyError(Key)
        data, _meta = self.objects[Key]
        return {"Body": FakeBody(data)}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        del Bucket
        self.calls.append(("put", Key))
        self.objects[Key] = (Body, kwargs)
        return {"ETag": f'"{hashlib.md5(Body).hexdigest()}"'}

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> dict[str, Any]:
        del Bucket
        deleted = []
        for item in Delete["Objects"]:
            key = item["Key"]
            self.calls.append(("delete", key))
            self.objects.pop(key, None)
            deleted.append({"Key": key})
        return {"Deleted": deleted}


@pytest.mark.parametrize("version", ["latest", "v0.0.4", "v1.2.3-rc.1", "v2.0.0-alpha.10"])
def test_validate_version_accepts_valid(version: str) -> None:
    assert docs_publish.validate_version(version) == version


@pytest.mark.parametrize("version", ["0.0.4", "stable", "../foo", "v1.2", "v0.0.4/extra", "", "main"])
def test_validate_version_rejects_invalid(version: str) -> None:
    with pytest.raises(ValueError):
        docs_publish.validate_version(version)


def test_build_manifest_lifecycle() -> None:
    # First publish is latest -> no stable alias yet.
    m1 = docs_publish.build_manifest([], "latest")
    assert m1["stable"] is None
    assert [v["name"] for v in m1["versions"]] == ["latest"]

    # Publishing v0.0.4 after latest sets stable and puts aliases first.
    m2 = docs_publish.build_manifest(docs_publish.extract_existing_versions(m1), "v0.0.4")
    assert m2["stable"] == "v0.0.4"
    assert [v["label"] for v in m2["versions"]] == ["stable (v0.0.4)", "latest (main)", "v0.0.4"]

    # Backfilling v0.0.3 keeps stable at v0.0.4 and orders releases newest-first.
    m3 = docs_publish.build_manifest(docs_publish.extract_existing_versions(m2), "v0.0.3")
    assert m3["stable"] == "v0.0.4"
    releases = [v["name"] for v in m3["versions"] if v["kind"] == "release"]
    assert releases == ["v0.0.4", "v0.0.3"]

    # Publishing prerelease v0.1.0-rc.1 does not advance stable but sorts above v0.0.4.
    m4 = docs_publish.build_manifest(docs_publish.extract_existing_versions(m3), "v0.1.0-rc.1")
    assert m4["stable"] == "v0.0.4"
    releases = [v["name"] for v in m4["versions"] if v["kind"] == "release"]
    assert releases == ["v0.1.0-rc.1", "v0.0.4", "v0.0.3"]

    # Publishing v0.1.0 advances stable.
    m5 = docs_publish.build_manifest(docs_publish.extract_existing_versions(m4), "v0.1.0")
    assert m5["stable"] == "v0.1.0"
    releases = [v["name"] for v in m5["versions"] if v["kind"] == "release"]
    assert releases == ["v0.1.0", "v0.1.0-rc.1", "v0.0.4", "v0.0.3"]


def test_parse_semver_precedence() -> None:
    tags = ["v0.1.0", "v0.1.0-rc.2", "v0.1.0-rc.1", "v0.1.0-alpha.10", "v0.1.0-alpha.2", "v0.0.9"]
    assert sorted(tags, key=docs_publish.parse_semver, reverse=True) == tags


def test_compute_sync_plan(tmp_path: Path) -> None:
    same_file = tmp_path / "same.html"
    same_file.write_bytes(b"same")
    mod_file = tmp_path / "mod.html"
    mod_file.write_bytes(b"new-content")
    new_file = tmp_path / "new.js"
    new_file.write_bytes(b"console.log(1)")

    same_md5 = hashlib.md5(b"same").hexdigest()
    old_md5 = hashlib.md5(b"old-content").hexdigest()

    local = {
        "latest/same.html": (same_file, same_md5, 4),
        "latest/mod.html": (mod_file, hashlib.md5(b"new-content").hexdigest(), len(b"new-content")),
        "latest/new.js": (new_file, hashlib.md5(b"console.log(1)").hexdigest(), len(b"console.log(1)")),
    }
    remote = {
        "latest/same.html": (f'"{same_md5}"', 4),
        "latest/mod.html": (f'"{old_md5}"', len(b"old-content")),
        "latest/stale.html": ('"deadbeef"', 10),
    }

    to_upload, to_delete = docs_publish.compute_sync_plan(local, remote)
    assert to_upload == ["latest/mod.html", "latest/new.js"]
    assert to_delete == ["latest/stale.html"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("index.html", "text/html; charset=utf-8"),
        ("app.js", "text/javascript; charset=utf-8"),
        ("style.css", "text/css; charset=utf-8"),
        ("logo.svg", "image/svg+xml; charset=utf-8"),
        ("versions.json", "application/json; charset=utf-8"),
        ("sitemap.xml", "application/xml; charset=utf-8"),
        ("vegam.wasm", "application/wasm"),
        ("objects.inv", "application/octet-stream"),
    ],
)
def test_guess_content_type(name: str, expected: str) -> None:
    assert docs_publish.guess_content_type(Path(name)) == expected


def test_publish_order_and_force_guard(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<h1>new</h1>", encoding="utf-8")
    (site / "same.txt").write_text("keep", encoding="utf-8")

    client = FakeS3Client(
        {
            "latest/same.txt": b"keep",
            "latest/old.html": b"remove-me",
            "v0.0.4/index.html": b"existing-release",
        }
    )

    result = docs_publish.publish(site, "latest", "vegam-docs", client, workers=2)
    assert result == {
        "version": "latest",
        "bucket": "vegam-docs",
        "dry_run": False,
        "uploaded": 1,
        "deleted": 1,
        "unchanged": 1,
        "stable": None,
    }
    assert client.calls == [
        ("put", "latest/index.html"),
        ("delete", "latest/old.html"),
        ("put", "versions.json"),
    ]
    manifest = json.loads(client.objects["versions.json"][0].decode("utf-8"))
    assert manifest["stable"] is None
    assert [v["name"] for v in manifest["versions"]] == ["latest"]
    assert client.objects["versions.json"][1]["ContentType"] == "application/json; charset=utf-8"

    # Existing release tag refuses overwrite without --force.
    with pytest.raises(RuntimeError, match="--force"):
        docs_publish.publish(site, "v0.0.4", "vegam-docs", client, workers=1)

    # With --force, overwrite succeeds and updates stable alias in versions.json.
    result_forced = docs_publish.publish(site, "v0.0.4", "vegam-docs", client, force=True, workers=1)
    assert result_forced["stable"] == "v0.0.4"
    manifest_after = json.loads(client.objects["versions.json"][0].decode("utf-8"))
    assert manifest_after["stable"] == "v0.0.4"
    assert [v["name"] for v in manifest_after["versions"]] == ["stable", "latest", "v0.0.4"]


def test_publish_dry_run_makes_no_writes(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<h1>hello</h1>", encoding="utf-8")

    client = FakeS3Client()
    result = docs_publish.publish(site, "v0.0.4", "vegam-docs", client, dry_run=True)
    assert result["uploaded"] == 1
    assert result["dry_run"] is True
    assert client.calls == []
    assert "versions.json" not in client.objects
