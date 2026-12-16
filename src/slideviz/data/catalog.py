"""Index JSON sidecars into a queryable SQLite database.

    uv run slideviz-index /path/to/data
    uv run slideviz-index --sql "SELECT file FROM slides WHERE dose_mg_per_kg > 200"

    from slideviz.data.catalog import build, query
    build(Path("/path/to/data"))
    query("SELECT file FROM slides WHERE dose_mg_per_kg > 200")

The index lives in the user cache directory, or wherever SLIDEVIZ_DB points.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from slideviz.data.provenance import check_layers
from slideviz.data.schema import COLUMNS, DERIVED, REQUIRED, Slide, create_table_sql
from slideviz.log import setup
from slideviz.settings import settings

log = logging.getLogger(__name__)


def default_db() -> Path:
    """Location of the index, settings.db (SLIDEVIZ_DB)."""
    return settings.db


SCHEMA = f"""
{create_table_sql()}
CREATE INDEX IF NOT EXISTS idx_block ON slides(serial_block);
CREATE INDEX IF NOT EXISTS idx_dose ON slides(dose_mg_per_kg);
"""


def split_scenes(data: dict) -> list[dict]:
    """One record per scene, or a single scene-0 record when the sidecar lists none."""
    scenes = data.pop("scenes", None)
    if not scenes:
        return [{**data, "scene": 0}]
    # a scene's own fields override the shared ones
    return [{**data, **scene, "scene": i if scene.get("scene") is None else scene["scene"]}
            for i, scene in enumerate(scenes)]


def sidecar_paths(root: Path) -> list[Path]:
    """Every .json under root, outside image stores."""
    found = []
    for folder, dirs, files in os.walk(root):
        # a .zarr store holds thousands of chunk files and no sidecars
        dirs[:] = [d for d in dirs if not d.endswith(".zarr")]
        found += [Path(folder) / name for name in files if name.endswith(".json")]
    return sorted(found)


def read_sidecars(directory: Path,
                  progress: Callable[[int, int], None] | None = None) -> list[dict]:
    """Load every sidecar under a directory, calling progress(done, total) per file."""
    root = directory.resolve()
    paths = sidecar_paths(root)
    records = []
    seen: dict[str, Path] = {}
    for done, path in enumerate(paths, 1):
        if progress:
            progress(done, len(paths))
        data = json.loads(path.read_text())
        # predictions, annotations and the stain reference sit beside the slides;
        # a slide sidecar names its image in `file`
        if not isinstance(data, dict) or "file" not in data:
            log.debug("skipping %s, not a slide sidecar", path.name)
            continue
        # excluded slides (controls, failures) stay on disk for provenance and out of the index
        if data.get("excluded"):
            log.info("skipping %s (%s)", path.name, data["excluded"])
            continue
        data["directory"] = str(root)  # the indexed root
        # maps beside the slides are named after the sidecar, which a view/ folder of links names apart from the image
        data["stem"] = path.name.split(".")[0]
        # path relative to the indexed root, subdirectories kept; a sidecar in a view/ folder of links names an image
        # elsewhere (../slides/<stem>.crop), which stays relative to the root
        data["file"] = os.path.relpath(os.path.normpath(path.parent / data["file"]), root)
        if data["file"] in seen:
            raise ValueError(f"{data['file']} is named by both {seen[data['file']]} and {path}")
        seen[data["file"]] = path
        records += split_scenes(data)  # a multi-scene sidecar becomes several rows
    return records


def _stale(conn: sqlite3.Connection) -> bool:
    """Whether the table's columns or their NOT NULL marks differ from the model; False without a table."""
    existing = [(r[1], bool(r[3])) for r in conn.execute("PRAGMA table_info(slides)")]
    expected = [(name, name in REQUIRED or name in DERIVED) for name in COLUMNS]
    return bool(existing) and existing != expected


def _drop_if_stale(conn: sqlite3.Connection) -> None:
    """Drop the table when its columns or their NOT NULL marks differ from the model."""
    if _stale(conn):
        conn.execute("DROP TABLE slides")


def index_is_stale(db_path: Path | None = None) -> bool:
    """Whether the index on disk was built for another version of the Slide model."""
    with sqlite3.connect(db_path or default_db()) as conn:
        return _stale(conn)


def check(records: list[dict]) -> None:
    """Validate every record against the Slide model, naming the file and the field."""
    for record in records:
        name = record.get("file", "<sidecar with no file field>")
        try:
            Slide(**record)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise ValueError(f"{name}: {problems}") from exc


def build(directory: Path, db_path: Path | None = None,
          progress: Callable[[int, int], None] | None = None) -> int:
    """Rebuild the index from the sidecars in a directory. Returns row count."""
    db_path = db_path or default_db()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    records = read_sidecars(directory, progress)
    check(records)  # raises before the database is opened, leaving the old index intact

    with sqlite3.connect(db_path) as conn:
        _drop_if_stale(conn)
        conn.executescript(SCHEMA)
        # Clear this directory's rows, then reinsert from the sidecars
        conn.execute("DELETE FROM slides WHERE directory = ?", (str(directory.resolve()),))
        conn.executemany(
            f"INSERT OR REPLACE INTO slides ({','.join(COLUMNS)}) "
            f"VALUES ({','.join('?' * len(COLUMNS))})",
            [tuple(r.get(c) for c in COLUMNS) for r in records],
        )

    return len(records)


def query(sql: str, params: tuple = (), db_path: Path | None = None) -> list[sqlite3.Row]:
    """Run a query and return the rows, accessible by column name."""
    with sqlite3.connect(db_path or default_db()) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def slide_path(row: sqlite3.Row) -> Path:
    """Full path to the image a row describes."""
    return Path(row["directory"]) / row["file"]


SUMMARY_SQL = """
SELECT species, substance, dose_mg_per_kg, stain,
       COUNT(DISTINCT directory || file) AS n,  -- distinct slides; n_scenes counts rows
       COUNT(*) AS n_scenes
FROM slides GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4
"""


def main() -> None:
    """Rebuild the index from the command line."""
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=Path, nargs="?", default=settings.data,
                        help="directory of slides and their sidecars (default SLIDEVIZ_DATA)")
    parser.add_argument("--db", type=Path, default=None,
                        help=f"index location (default {default_db()})")
    parser.add_argument("--sql", help="run a query against the index and print the rows")
    parser.add_argument("--check", action="store_true",
                        help="validate the sidecars without building the index")
    parser.add_argument("--layers", action="store_true",
                        help="with --check: every listed layer file exists and matches its sha256")
    parser.add_argument("--schema", action="store_true",
                        help="print the sidecar JSON Schema and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="log at debug level")
    args = parser.parse_args()
    setup(args.verbose)

    if args.schema:
        print(json.dumps(Slide.model_json_schema(), indent=2))
        return

    if args.sql:
        for row in query(args.sql, db_path=args.db):
            print("  ".join(str(v) for v in row))
        return

    if args.directory is None:
        parser.error("give a directory to index, or --sql to query")
    if not args.directory.is_dir():
        parser.error(f"not a directory: {args.directory}")

    if args.check:  # validation only, for a new batch of sidecars
        records = read_sidecars(args.directory)
        check(records)
        log.info("%d records valid", len(records))
        if args.layers:
            problems = [p for path in sidecar_paths(args.directory.resolve()) for p in check_layers(path)]
            for problem in problems:
                log.error("  %s", problem)
            log.info("layers: %d problems", len(problems))
            if problems:
                raise SystemExit(1)
        return

    db = args.db or default_db()
    count = build(args.directory, db)
    files = query("SELECT COUNT(DISTINCT file) FROM slides WHERE directory = ?",
                  (str(args.directory.resolve()),), db_path=db)[0][0]
    scenes = "" if count == files else f" ({count} scenes)"  # they differ only on multi-scene data
    log.info("indexed %d slides%s into %s", files, scenes, db)

    for row in query(SUMMARY_SQL, db_path=db):
        # scene count shown only where it differs from the slide count
        scenes = "" if row["n_scenes"] == row["n"] else f"  ({row['n_scenes']} scenes)"
        # substance and dose are left out for slides that carry none
        dose = row["dose_mg_per_kg"]
        dose_text = f"{dose:>3} mg/kg" if dose is not None else ""
        log.info("  %s %s %s %-7s %d%s", row["species"], row["substance"] or "", dose_text,
                 row["stain"], row["n"], scenes)


if __name__ == "__main__":
    main()
