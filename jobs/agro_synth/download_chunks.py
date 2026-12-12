# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

DEFAULT_REPO = "EdwardSJ151/agrodata"
RELEASE_PREFIX = "releases/v2-chunks-prepared"
DEFAULT_REVISION = "bd2b74fe86b6a38698b591e599fee9f95a18ef0d"
DEFAULT_OUTPUT = Path("inputs/ready-v3")


def sha256(path: Path) -> str:
    """Hash large files without loading the archive into memory."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify_chunks(root: Path, release: dict, *, full: bool = True) -> int:
    """Verify index identity and optionally every eligible chunk's original text hash."""
    for name, expected in release["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Release metadata path escapes the downloaded directory")
        if sha256(path) != expected:
            raise ValueError(f"Downloaded {name} does not match this release")
    count = 0
    with (root / "index.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("held_for_source_review") or row.get("duplicate_of"):
                continue
            path = (root / row["file"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Chunk path escapes the downloaded directory")
            if not path.is_file():
                raise ValueError(f"Missing chunk: {row['chunk_id']}")
            if full:
                text = path.read_text().removesuffix("\n")
                if hashlib.sha256(text.encode()).hexdigest() != row["text_sha256"]:
                    raise ValueError(f"Chunk checksum mismatch: {row['chunk_id']}")
            count += 1
    if count != release["eligible_chunks"]:
        raise ValueError("Eligible chunk count differs from the release manifest")
    return count


def install_archive(archive: Path, output: Path, release: dict) -> Path:
    """Verify and unpack into a temporary directory, then install without overwriting seeds."""
    if archive.stat().st_size != release["archive"]["bytes"] or sha256(archive) != release["archive"]["sha256"]:
        raise ValueError("Chunk archive checksum or size mismatch")
    output.mkdir(parents=True, exist_ok=True)
    target = output / "chunks_v2"
    if target.exists():
        raise FileExistsError(f"{target} already exists; choose another output directory")
    with tempfile.TemporaryDirectory(prefix=".chunks-download-", dir=output) as staging_name:
        staging = Path(staging_name)
        with tarfile.open(archive, "r:gz") as stream:
            seen: set[str] = set()
            for member in stream:
                path = PurePosixPath(member.name)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or "\\" in member.name
                    or not path.parts
                    or path.parts[0] != "chunks_v2"
                    or not (member.isfile() or member.isdir())
                    or member.name in seen
                ):
                    raise ValueError(f"Unsafe or duplicate archive member: {member.name}")
                seen.add(member.name)
                destination = staging.joinpath(*path.parts)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    source = stream.extractfile(member)
                    if source is None:
                        raise ValueError(f"Unreadable archive member: {member.name}")
                    with source, destination.open("wb") as writer:
                        shutil.copyfileobj(source, writer)
        unpacked = staging / "chunks_v2"
        count = verify_chunks(unpacked, release)
        (unpacked / ".hf_release.json").write_text(json.dumps(release, indent=2) + "\n")
        unpacked.rename(target)
    print(f"Verified {count:,} chunks in {target}")
    return target


def download(
    repo_id: str,
    revision: str,
    output: Path,
    cache_dir: Path | None = None,
    verify: bool = False,
    release_prefix: str = RELEASE_PREFIX,
) -> Path:
    """Download the pinned release using HF's cache/resume support and existing HF credentials."""
    from huggingface_hub import hf_hub_download

    kwargs = {"repo_id": repo_id, "repo_type": "dataset", "revision": revision, "cache_dir": cache_dir}
    manifest = Path(hf_hub_download(filename=f"{release_prefix}/release.json", **kwargs))
    release = json.loads(manifest.read_text())
    existing = output / "chunks_v2"
    if existing.exists():
        marker = existing / ".hf_release.json"
        if not marker.is_file() or json.loads(marker.read_text()) != release:
            raise FileExistsError(f"{existing} contains a different or unregistered release; choose another output")
        count = verify_chunks(existing, release, full=verify)
        print(f"Already downloaded: {count:,} chunks in {existing}")
        return existing
    archive = Path(hf_hub_download(filename=release["archive"]["path"], **kwargs))
    return install_archive(archive, output, release)


def main() -> None:
    """Download this job's input corpus from any working directory."""
    parser = argparse.ArgumentParser(description="Download and verify the V2 generation chunks")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--release-prefix", default=RELEASE_PREFIX)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--verify", action="store_true", help="Rehash all chunks when reusing an existing download")
    args = parser.parse_args()
    download(args.repo_id, args.revision, args.output, args.cache_dir, args.verify, args.release_prefix)


if __name__ == "__main__":
    main()
