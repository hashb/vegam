"""Publish a built Sphinx HTML directory to Cloudflare R2 under a version prefix.

Usage (requires boto3; in CI run via ``uv run --with boto3``)::

    python3 tools/ci/docs_publish.py --source docs/_build/html --version latest
    python3 tools/ci/docs_publish.py --source docs/_build/html --version v0.0.4
    python3 tools/ci/docs_publish.py --source docs/_build/html --version v0.0.4 --force

Environment variables:
    CLOUDFLARE_ACCOUNT_ID   Cloudflare account ID (or pass --account-id)
    R2_DOCS_BUCKET          R2 bucket name (default: vegam-docs)
    R2_ACCESS_KEY_ID        R2 S3-compatible access key ID
    R2_SECRET_ACCESS_KEY    R2 S3-compatible secret access key
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

RELEASE_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$")
VERSION_RE = re.compile(r"^(?:latest|v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)$")

CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".gif": "image/gif",
    ".html": "text/html; charset=utf-8",
    ".ico": "image/x-icon",
    ".inv": "application/octet-stream",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".rst": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".wasm": "application/wasm",
    ".webp": "image/webp",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".xml": "application/xml; charset=utf-8",
}


def validate_version(version: str) -> str:
    """Validate and return a publishable version prefix (``latest`` or ``vX.Y.Z``)."""
    cleaned = version.strip()
    if not VERSION_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid docs version {version!r}: expected 'latest' or a release tag like 'v0.0.4' or 'v0.1.0-rc.1'."
        )
    return cleaned


def is_prerelease(tag: str) -> bool:
    """Return True if a valid release tag includes a semver prerelease suffix."""
    match = RELEASE_TAG_RE.fullmatch(tag)
    if match is None:
        raise ValueError(f"Invalid release tag {tag!r}.")
    return match.group(4) is not None


def parse_semver(tag: str) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
    """Parse a release tag into a sortable semver precedence key."""
    match = RELEASE_TAG_RE.fullmatch(tag)
    if match is None:
        raise ValueError(f"Invalid release tag {tag!r}.")
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    prerelease = match.group(4)
    if prerelease is None:
        return (major, minor, patch, 1, ())
    identifiers: list[tuple[int, int | str]] = []
    for ident in prerelease.split("."):
        if ident.isdigit():
            identifiers.append((0, int(ident)))
        else:
            identifiers.append((1, ident))
    return (major, minor, patch, 0, tuple(identifiers))


def extract_existing_versions(manifest: dict[str, Any] | None) -> list[str]:
    """Extract existing concrete version prefixes from a parsed ``versions.json``."""
    if not isinstance(manifest, dict):
        return []
    entries = manifest.get("versions")
    if not isinstance(entries, list):
        return []
    result: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if isinstance(name, str) and VERSION_RE.fullmatch(name):
            result.append(name)
    return result


def build_manifest(existing_versions: Iterable[str], published_version: str) -> dict[str, Any]:
    """Merge ``published_version`` into the existing version list and build ``versions.json``."""
    published = validate_version(published_version)
    merged: set[str] = {published}
    for item in existing_versions:
        if isinstance(item, str) and VERSION_RE.fullmatch(item):
            merged.add(item)

    has_latest = "latest" in merged
    releases = sorted((v for v in merged if v != "latest"), key=parse_semver, reverse=True)
    stable = next((v for v in releases if not is_prerelease(v)), None)

    versions: list[dict[str, str]] = []
    if stable is not None:
        versions.append(
            {
                "name": "stable",
                "version": stable,
                "label": f"stable ({stable})",
                "url": "/stable/",
                "kind": "alias",
            }
        )
    if has_latest:
        versions.append(
            {
                "name": "latest",
                "version": "main",
                "label": "latest (main)",
                "url": "/latest/",
                "kind": "dev",
            }
        )
    for tag in releases:
        versions.append(
            {
                "name": tag,
                "version": tag,
                "label": tag,
                "url": f"/{tag}/",
                "kind": "release",
            }
        )

    return {"stable": stable, "versions": versions}


def guess_content_type(path: Path) -> str:
    """Determine the HTTP Content-Type header for a static documentation file."""
    suffix = path.suffix.lower()
    if suffix in CONTENT_TYPES:
        return CONTENT_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(path.name)
    if guessed:
        if guessed.startswith("text/") and "charset=" not in guessed:
            return f"{guessed}; charset=utf-8"
        return guessed
    return "application/octet-stream"


def scan_local_files(source: Path, version: str) -> dict[str, tuple[Path, str, int]]:
    """Scan ``source`` and return ``{object_key: (path, md5_hex, size_bytes)}``."""
    if not source.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source}")
    files: dict[str, tuple[Path, str, int]] = {}
    for file_path in sorted(source.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(source).as_posix()
        key = f"{version}/{rel}"
        digest = hashlib.md5()
        size = 0
        with file_path.open("rb") as handle:
            while chunk := handle.read(65536):
                digest.update(chunk)
                size += len(chunk)
        files[key] = (file_path, digest.hexdigest(), size)
    if not files:
        raise ValueError(f"Source directory contains no files: {source}")
    return files


def compute_sync_plan(
    local_files: dict[str, tuple[Path, str, int]],
    remote_objects: dict[str, tuple[str, int]],
) -> tuple[list[str], list[str]]:
    """Return sorted ``(to_upload, to_delete)`` object keys."""
    to_upload: list[str] = []
    for key, (_path, md5_hex, size) in local_files.items():
        remote = remote_objects.get(key)
        if remote is None:
            to_upload.append(key)
            continue
        remote_etag, remote_size = remote
        normalized_etag = remote_etag.strip('"').lower()
        if normalized_etag != md5_hex.lower() or remote_size != size:
            to_upload.append(key)

    to_delete = sorted(set(remote_objects) - set(local_files))
    return sorted(to_upload), to_delete


def _list_remote_objects(s3_client: Any, bucket: str, prefix: str) -> dict[str, tuple[str, int]]:
    objects: dict[str, tuple[str, int]] = {}
    continuation_token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if continuation_token is not None:
            kwargs["ContinuationToken"] = continuation_token
        response = s3_client.list_objects_v2(**kwargs)
        for item in response.get("Contents", []):
            key = item["Key"]
            etag = item.get("ETag", "")
            size = int(item.get("Size", 0))
            objects[key] = (etag, size)
        if not response.get("IsTruncated"):
            break
        continuation_token = response.get("NextContinuationToken")
    return objects


def _is_not_found_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error", {})
        if isinstance(error, dict) and error.get("Code") in ("NoSuchKey", "404", "NotFound"):
            return True
    return False


def _read_remote_manifest(s3_client: Any, bucket: str) -> dict[str, Any] | None:
    try:
        response = s3_client.get_object(Bucket=bucket, Key="versions.json")
    except Exception as exc:
        if _is_not_found_error(exc):
            return None
        raise
    body = response["Body"].read()
    if isinstance(body, bytes):
        text = body.decode("utf-8")
    else:
        text = str(body)
    return json.loads(text)


def _create_r2_client(account_id: str) -> Any:
    import boto3
    from botocore.config import Config

    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not access_key or not secret_key:
        raise RuntimeError("R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY must be set.")
    return boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(retries={"max_attempts": 5, "mode": "standard"}),
    )


def publish(
    source: Path,
    version: str,
    bucket: str,
    s3_client: Any,
    *,
    force: bool = False,
    dry_run: bool = False,
    workers: int = 16,
) -> dict[str, Any]:
    """Sync ``source`` to ``s3://{bucket}/{version}/`` and update ``versions.json``."""
    validated_version = validate_version(version)
    prefix = f"{validated_version}/"

    local_files = scan_local_files(source, validated_version)
    remote_objects = _list_remote_objects(s3_client, bucket, prefix)

    if validated_version != "latest" and remote_objects and not force:
        raise RuntimeError(
            f"Docs version {validated_version!r} already exists in bucket {bucket!r} "
            f"({len(remote_objects)} objects under {prefix}). Pass --force to overwrite."
        )

    to_upload, to_delete = compute_sync_plan(local_files, remote_objects)
    existing_manifest = _read_remote_manifest(s3_client, bucket)
    manifest = build_manifest(extract_existing_versions(existing_manifest), validated_version)

    if not dry_run:

        def upload_one(key: str) -> None:
            file_path, _md5_hex, _size = local_files[key]
            content_type = guess_content_type(file_path)
            with file_path.open("rb") as handle:
                s3_client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=handle.read(),
                    ContentType=content_type,
                )

        if to_upload:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                futures = [executor.submit(upload_one, key) for key in to_upload]
                for future in as_completed(futures):
                    future.result()

        for start in range(0, len(to_delete), 1000):
            batch = [{"Key": key} for key in to_delete[start : start + 1000]]
            s3_client.delete_objects(Bucket=bucket, Delete={"Objects": batch, "Quiet": True})

        manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        s3_client.put_object(
            Bucket=bucket,
            Key="versions.json",
            Body=manifest_bytes,
            ContentType="application/json; charset=utf-8",
            CacheControl="public, max-age=60, stale-while-revalidate=300",
        )

    return {
        "version": validated_version,
        "bucket": bucket,
        "dry_run": dry_run,
        "uploaded": len(to_upload),
        "deleted": len(to_delete),
        "unchanged": len(local_files) - len(to_upload),
        "stable": manifest["stable"],
    }


def _write_summary(result: dict[str, Any]) -> None:
    mode = " (dry run)" if result["dry_run"] else ""
    lines = [
        f"Published docs `{result['version']}` to `r2://{result['bucket']}/{result['version']}/`{mode}",
        f"- Uploaded: {result['uploaded']}, unchanged: {result['unchanged']}, deleted: {result['deleted']}",
        f"- Stable alias: `{result['stable'] or 'none'}`",
    ]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="Path to built Sphinx HTML directory")
    parser.add_argument("--version", required=True, help="Target prefix: 'latest' or release tag 'vX.Y.Z'")
    parser.add_argument(
        "--bucket",
        default=os.environ.get("R2_DOCS_BUCKET", "vegam-docs"),
        help="Target R2 bucket name (default: R2_DOCS_BUCKET or 'vegam-docs')",
    )
    parser.add_argument(
        "--account-id",
        default=os.environ.get("CLOUDFLARE_ACCOUNT_ID", ""),
        help="Cloudflare account ID (default: CLOUDFLARE_ACCOUNT_ID)",
    )
    parser.add_argument("--force", action="store_true", help="Allow overwriting an existing release tag")
    parser.add_argument("--dry-run", action="store_true", help="Plan uploads and deletions without writing to R2")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent upload worker count (default: 16)")
    args = parser.parse_args(argv)

    account_id = args.account_id.strip()
    if not account_id:
        print("error: --account-id or CLOUDFLARE_ACCOUNT_ID is required.", file=sys.stderr)
        return 1

    try:
        client = _create_r2_client(account_id)
        result = publish(
            args.source,
            args.version,
            args.bucket,
            client,
            force=args.force,
            dry_run=args.dry_run,
            workers=args.workers,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    _write_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
