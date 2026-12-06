"""Create / download / restore Qdrant snapshots for ``research_chunks_v1``.

Aligns with Project prefs: prefer snapshot/export over re-embed.

Examples::

    python -m scripts.qdrant_snapshot create
    python -m scripts.qdrant_snapshot create -o data/exports/qdrant_snapshots
    python -m scripts.qdrant_snapshot restore path/to/collection-….snapshot
    python -m scripts.qdrant_snapshot list
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from rag.config.paths import DATA_DIR
from rag.config.settings import get_settings
from rag.retrieve.qdrant_ops import get_qdrant_client, normalize_qdrant_url

DEFAULT_SNAP_DIR = DATA_DIR / "exports" / "qdrant_snapshots"


def create_snapshot(*, dest_dir: Path | None = None, collection: str | None = None) -> Path | None:
    """Create a collection snapshot and download it to ``dest_dir``."""
    settings = get_settings()
    collection = collection or settings.qdrant_collection
    dest_dir = Path(dest_dir or DEFAULT_SNAP_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)

    client = get_qdrant_client()
    # qdrant-client: create_snapshot returns SnapshotDescription
    snap = client.create_snapshot(collection_name=collection)
    name = getattr(snap, "name", None) or (snap.get("name") if isinstance(snap, dict) else None)
    if not name:
        raise RuntimeError(f"create_snapshot returned no name: {snap!r}")

    # Prefer HTTP download (works for remote + local).
    import httpx

    base = normalize_qdrant_url(settings.qdrant_url).rstrip("/")
    url = f"{base}/collections/{collection}/snapshots/{name}"
    headers = {}
    if settings.qdrant_api_key:
        headers["api-key"] = settings.qdrant_api_key

    out = dest_dir / name
    with httpx.Client(timeout=600.0, follow_redirects=True) as http:
        with http.stream("GET", url, headers=headers) as resp:
            resp.raise_for_status()
            with out.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
    return out


def list_snapshots(*, collection: str | None = None) -> list[str]:
    settings = get_settings()
    collection = collection or settings.qdrant_collection
    client = get_qdrant_client()
    snaps = client.list_snapshots(collection_name=collection) or []
    names = []
    for s in snaps:
        name = getattr(s, "name", None) or (s.get("name") if isinstance(s, dict) else None)
        if name:
            names.append(str(name))
    return names


def restore_snapshot(
    snapshot_path: str | Path,
    *,
    collection: str | None = None,
    container: str = "project-rag-atlas-qdrant-1",
    qdrant_http: str = "http://localhost:6333",
) -> dict:
    """Restore a local ``.snapshot`` into compose Qdrant via docker cp + recover API.

    For remote/shared Qdrant, upload the snapshot to the server's snapshot
    storage and call the recover endpoint there instead.
    """
    import subprocess
    import httpx

    settings = get_settings()
    collection = collection or settings.qdrant_collection
    snapshot_path = Path(snapshot_path)
    if not snapshot_path.is_file():
        raise FileNotFoundError(snapshot_path)

    name = snapshot_path.name
    # docker cp into container
    remote = f"{container}:/qdrant/snapshots/{name}"
    cp = subprocess.run(
        ["docker", "cp", str(snapshot_path.resolve()), remote],
        capture_output=True,
        text=True,
    )
    if cp.returncode != 0:
        raise RuntimeError(
            "docker cp failed — is local compose Qdrant running?\n"
            f"stderr: {cp.stderr}\n"
            "Fallback: copy the file into the server snapshot dir manually, then:\n"
            f'curl -X PUT "{qdrant_http}/collections/{collection}/snapshots/recover" '
            f"-H 'Content-Type: application/json' "
            f'-d \'{{"location":"file:///qdrant/snapshots/{name}"}}\''
        )

    url = f"{qdrant_http.rstrip('/')}/collections/{collection}/snapshots/recover"
    with httpx.Client(timeout=600.0) as http:
        resp = http.put(url, json={"location": f"file:///qdrant/snapshots/{name}"})
        resp.raise_for_status()
        body = resp.json()
    # Wait briefly for green
    time.sleep(1.0)
    info = httpx.get(f"{qdrant_http.rstrip('/')}/collections/{collection}", timeout=30.0)
    return {"recover": body, "collection": info.json() if info.status_code == 200 else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qdrant snapshot create/restore for research_chunks_v1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("create", help="Create + download collection snapshot")
    p_c.add_argument("-o", "--output-dir", type=Path, default=DEFAULT_SNAP_DIR)
    p_c.add_argument("--collection", default=None)

    p_l = sub.add_parser("list", help="List remote collection snapshots")
    p_l.add_argument("--collection", default=None)

    p_r = sub.add_parser("restore", help="Restore snapshot into local compose Qdrant")
    p_r.add_argument("snapshot", type=Path)
    p_r.add_argument("--collection", default=None)
    p_r.add_argument("--container", default="project-rag-atlas-qdrant-1")
    p_r.add_argument("--http", default="http://localhost:6333")

    args = parser.parse_args(argv)
    if args.cmd == "create":
        path = create_snapshot(dest_dir=args.output_dir, collection=args.collection)
        print(path)
        return 0
    if args.cmd == "list":
        for name in list_snapshots(collection=args.collection):
            print(name)
        return 0
    if args.cmd == "restore":
        result = restore_snapshot(
            args.snapshot,
            collection=args.collection,
            container=args.container,
            qdrant_http=args.http,
        )
        print(result)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
