"""Export / import a portable ATLAS tutor + memory bundle.

Bundle layout (zip or directory)::

    atlas-tutor-bundle/
      MANIFEST.json
      README.md
      memory/atlas_memory.sqlite
      memory/dump.json          # optional JSON mirror of tables
      sessions/*.json           # episodic session files
      cache/*.jsonl             # semantic cache namespaces
      lab/demos.json            # optional demo lab
      lab/lessons.json
      qdrant/README.md          # how to snapshot/restore research_chunks_v1
      qdrant/*.snapshot         # optional, if created during export

CLI::

    python -m backend.tutor_bundle export -o exports/atlas-tutor-bundle.zip
    python -m backend.tutor_bundle import exports/atlas-tutor-bundle.zip
    python -m backend.tutor_bundle export --with-qdrant-snapshot
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend import tutor_cache
from backend import tutor_memory
from rag.config.paths import DATA_DIR
from rag.config.settings import get_settings

BUNDLE_FORMAT = "atlas-tutor-bundle"
BUNDLE_VERSION = 1

SESSIONS_DIR = DATA_DIR / "tutor_sessions"
LAB_DIR = DATA_DIR / "tutor_lab"
EXPORTS_DIR = DATA_DIR / "exports"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _qdrant_readme() -> str:
    settings = get_settings()
    collection = settings.qdrant_collection
    return f"""# Qdrant corpus (`{collection}`) — portable restore

This tutor bundle may include a snapshot under `qdrant/` when exported with
`--with-qdrant-snapshot`. Prefer snapshot restore over re-embedding.

## Create a snapshot (source machine)

```bash
# API helper (writes under data/exports/qdrant_snapshots/)
python -m scripts.qdrant_snapshot create

# or HTTP against local compose Qdrant
curl -X POST "http://localhost:6333/collections/{collection}/snapshots"
```

## Restore on a new PC

1. Start local stack: `./scripts/start_stack.sh --qdrant-only`
2. Copy the `.snapshot` into the Qdrant container snapshots dir (or use the helper):

```bash
python -m scripts.qdrant_snapshot restore path/to/{collection}-….snapshot

# Manual equivalent:
# docker cp SNAP.snapshot project-rag-atlas-qdrant-1:/qdrant/snapshots/SNAP.snapshot
# curl -X PUT "http://localhost:6333/collections/{collection}/snapshots/recover" \\
#   -H 'Content-Type: application/json' \\
#   -d '{{"location":"file:///qdrant/snapshots/SNAP.snapshot"}}'
```

3. Verify: `curl -s http://localhost:6333/collections/{collection} | python3 -m json.tool`
4. Point `.env` at local Qdrant: `QDRANT_URL=http://localhost:6333`
5. Import this tutor bundle: `python -m backend.tutor_bundle import atlas-tutor-bundle.zip`

See also `docs/rag-db-usage-and-hosting.md` (Snapshot / Drive restore).
"""


def _bundle_readme() -> str:
    return """# ATLAS tutor portable bundle

Contains durable learner memory + optional RAG corpus snapshot pointers.

| Path | Memory kind |
|------|-------------|
| `memory/atlas_memory.sqlite` | Canonical store (episodic, graph, paper mastery, semantic cache) |
| `sessions/*.json` | Episodic session mirrors |
| `cache/*.jsonl` | Semantic cache files |
| `lab/` | Demo / lesson registry |
| `qdrant/` | Snapshot + restore notes for `research_chunks_v1` |

## Import on a new PC

```bash
# 1) Clone repo, install, start Qdrant
./scripts/start_stack.sh --qdrant-only
python -m scripts.qdrant_snapshot restore qdrant/*.snapshot   # if present

# 2) Import tutor memory
python -m backend.tutor_bundle import atlas-tutor-bundle.zip

# 3) Run API + UI
uvicorn backend.app:app --host 127.0.0.1 --port 8000
# open /ui/ — resume via GET /tutor/session?session_id=…
```
"""


def build_bundle_dir(
    dest: Path,
    *,
    with_qdrant_snapshot: bool = False,
    session_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Materialize a bundle directory. Returns MANIFEST dict."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    # Ensure memory DB is warm / schema present.
    tutor_memory.ensure_schema()

    # Sync any on-disk sessions into SQLite before copy.
    if SESSIONS_DIR.is_dir():
        for path in SESSIONS_DIR.glob("*.json"):
            try:
                session = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if session_ids and session.get("session_id") not in session_ids:
                continue
            if session.get("session_id"):
                tutor_memory.upsert_session(session)

    # Sync JSONL cache into SQLite.
    cache_dir = tutor_cache.cache_dir()
    if cache_dir.is_dir():
        for path in cache_dir.glob("*.jsonl"):
            ns = path.stem
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not row.get("sha256"):
                    continue
                tutor_memory.upsert_cache_row(
                    namespace=ns,
                    sha256=str(row["sha256"]),
                    key_preview=row.get("key_preview"),
                    embedding=row.get("embedding") if isinstance(row.get("embedding"), list) else [],
                    value=row.get("value"),
                    stored_at=row.get("stored_at"),
                )

    mem_dir = dest / "memory"
    mem_dir.mkdir(parents=True)
    shutil.copy2(tutor_memory.db_path(), mem_dir / "atlas_memory.sqlite")
    _write_json(mem_dir / "dump.json", tutor_memory.export_tables_as_dicts())

    sess_out = dest / "sessions"
    sess_out.mkdir()
    n_sessions = 0
    if SESSIONS_DIR.is_dir():
        for path in SESSIONS_DIR.glob("*.json"):
            if session_ids and path.stem not in session_ids:
                continue
            shutil.copy2(path, sess_out / path.name)
            n_sessions += 1

    cache_out = dest / "cache"
    cache_out.mkdir()
    n_cache_files = 0
    if cache_dir.is_dir():
        for path in cache_dir.glob("*.jsonl"):
            shutil.copy2(path, cache_out / path.name)
            n_cache_files += 1

    lab_out = dest / "lab"
    lab_out.mkdir()
    if LAB_DIR.is_dir():
        for name in ("demos.json", "lessons.json"):
            src = LAB_DIR / name
            if src.is_file():
                shutil.copy2(src, lab_out / name)

    qdrant_out = dest / "qdrant"
    qdrant_out.mkdir()
    (qdrant_out / "README.md").write_text(_qdrant_readme(), encoding="utf-8")
    snapshot_name = None
    if with_qdrant_snapshot:
        try:
            from scripts.qdrant_snapshot import create_snapshot

            snap_path = create_snapshot(dest_dir=qdrant_out)
            snapshot_name = snap_path.name if snap_path else None
        except Exception as exc:  # noqa: BLE001
            (qdrant_out / "SNAPSHOT_ERROR.txt").write_text(str(exc), encoding="utf-8")

    (dest / "README.md").write_text(_bundle_readme(), encoding="utf-8")
    settings = get_settings()
    manifest = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "created_at": _utc_now(),
        "collection": settings.qdrant_collection,
        "memory": tutor_memory.stats(),
        "counts": {
            "sessions": n_sessions,
            "cache_files": n_cache_files,
            "qdrant_snapshot": snapshot_name,
        },
        "memory_kinds": list(tutor_memory.MEMORY_KINDS),
    }
    _write_json(dest / "MANIFEST.json", manifest)
    return manifest


def zip_bundle(src_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src_dir.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=str(path.relative_to(src_dir)))
    return zip_path


def export_bundle(
    output: str | Path,
    *,
    with_qdrant_snapshot: bool = False,
    session_ids: list[str] | None = None,
) -> dict[str, Any]:
    output = Path(output)
    with tempfile.TemporaryDirectory(prefix="atlas-bundle-") as tmp:
        tmp_dir = Path(tmp) / "atlas-tutor-bundle"
        manifest = build_bundle_dir(
            tmp_dir,
            with_qdrant_snapshot=with_qdrant_snapshot,
            session_ids=session_ids,
        )
        if output.suffix == ".zip" or str(output).endswith(".zip"):
            zip_bundle(tmp_dir, output)
            manifest["artifact"] = str(output.resolve())
        else:
            if output.exists():
                shutil.rmtree(output)
            shutil.copytree(tmp_dir, output)
            manifest["artifact"] = str(output.resolve())
    return manifest


def _safe_zip_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract zip members only if they stay under ``dest`` (block zip-slip)."""
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for info in zf.infolist():
        name = info.filename
        if not name or name.startswith("/") or name.startswith("\\"):
            raise ValueError(f"refusing absolute zip member: {name!r}")
        # Normalize Windows separators before join.
        target = (dest / name.replace("\\", "/")).resolve()
        try:
            target.relative_to(dest)
        except ValueError as exc:
            raise ValueError(f"zip slip blocked: {name!r}") from exc
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info, "r") as src, target.open("wb") as out:
            out.write(src.read())


def _extract_to(path: Path, dest: Path) -> Path:
    if path.is_dir():
        # Prefer nested atlas-tutor-bundle if present.
        nested = path / "atlas-tutor-bundle"
        return nested if nested.is_dir() else path
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "r") as zf:
        _safe_zip_extract(zf, dest)
    nested = dest / "atlas-tutor-bundle"
    if nested.is_dir():
        return nested
    # Flat zip rooted at bundle files
    if (dest / "MANIFEST.json").is_file():
        return dest
    # Single top-level folder
    kids = [p for p in dest.iterdir() if p.is_dir()]
    if len(kids) == 1 and (kids[0] / "MANIFEST.json").is_file():
        return kids[0]
    return dest


def import_bundle(
    source: str | Path,
    *,
    replace_memory: bool = True,
) -> dict[str, Any]:
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"bundle not found: {source}")

    with tempfile.TemporaryDirectory(prefix="atlas-import-") as tmp:
        root = _extract_to(source, Path(tmp) / "extracted")
        manifest_path = root / "MANIFEST.json"
        manifest = {}
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Memory SQLite
        sqlite_src = root / "memory" / "atlas_memory.sqlite"
        tutor_memory.memory_dir()
        if sqlite_src.is_file():
            if replace_memory or not tutor_memory.db_path().exists():
                shutil.copy2(sqlite_src, tutor_memory.db_path())
            else:
                # Merge: load dump sessions into existing DB
                dump = root / "memory" / "dump.json"
                if dump.is_file():
                    data = json.loads(dump.read_text(encoding="utf-8"))
                    for row in (data.get("kinds") or {}).get("episodic") or []:
                        payload = row.get("payload_json")
                        if isinstance(payload, str):
                            try:
                                session = json.loads(payload)
                            except json.JSONDecodeError:
                                continue
                            if session.get("session_id"):
                                tutor_memory.upsert_session(session)

        # Sessions JSON mirrors
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        sess_src = root / "sessions"
        n_sessions = 0
        if sess_src.is_dir():
            for path in sess_src.glob("*.json"):
                shutil.copy2(path, SESSIONS_DIR / path.name)
                n_sessions += 1
                try:
                    session = json.loads(path.read_text(encoding="utf-8"))
                    if session.get("session_id"):
                        tutor_memory.upsert_session(session)
                except (OSError, json.JSONDecodeError):
                    pass

        # Semantic cache files
        cache_dest = tutor_cache.cache_dir()
        n_cache = 0
        cache_src = root / "cache"
        if cache_src.is_dir():
            for path in cache_src.glob("*.jsonl"):
                shutil.copy2(path, cache_dest / path.name)
                n_cache += 1

        # Lab
        lab_src = root / "lab"
        if lab_src.is_dir():
            LAB_DIR.mkdir(parents=True, exist_ok=True)
            for path in lab_src.glob("*.json"):
                shutil.copy2(path, LAB_DIR / path.name)

        # Note any qdrant snapshots for the caller
        snaps = []
        qdir = root / "qdrant"
        if qdir.is_dir():
            snaps = [p.name for p in qdir.glob("*.snapshot")]

        tutor_memory.ensure_schema()
        return {
            "ok": True,
            "manifest": manifest,
            "imported_sessions": n_sessions,
            "imported_cache_files": n_cache,
            "memory": tutor_memory.stats(),
            "qdrant_snapshots": snaps,
            "qdrant_readme": str((qdir / "README.md").resolve()) if qdir.is_dir() else None,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ATLAS tutor state export/import")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export portable tutor bundle")
    p_exp.add_argument(
        "-o",
        "--output",
        default=str(EXPORTS_DIR / f"atlas-tutor-bundle-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.zip"),
    )
    p_exp.add_argument(
        "--with-qdrant-snapshot",
        action="store_true",
        help="Also create research_chunks_v1 snapshot into the bundle",
    )
    p_exp.add_argument(
        "--session-id",
        action="append",
        dest="session_ids",
        help="Limit export to specific session id(s)",
    )

    p_imp = sub.add_parser("import", help="Import tutor bundle on this machine")
    p_imp.add_argument("source", help="Zip path or extracted bundle directory")
    p_imp.add_argument(
        "--merge",
        action="store_true",
        help="Merge into existing SQLite instead of replacing it",
    )

    p_stat = sub.add_parser("stats", help="Show local memory DB stats")

    args = parser.parse_args(argv)
    if args.cmd == "export":
        manifest = export_bundle(
            args.output,
            with_qdrant_snapshot=args.with_qdrant_snapshot,
            session_ids=args.session_ids,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.cmd == "import":
        result = import_bundle(args.source, replace_memory=not args.merge)
        print(json.dumps(result, indent=2))
        return 0
    if args.cmd == "stats":
        print(json.dumps(tutor_memory.stats(), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
