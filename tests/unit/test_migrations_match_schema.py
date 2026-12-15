"""The Alembic migrations build the schema the store actually uses.

The store creates its tables from SQLAlchemy metadata and backfills new
columns itself; nothing ran the migrations, so they drifted unnoticed —
`story_frames.primary_key` was added to the store and never to a migration.
Whoever runs `alembic upgrade head` (a hosted deployment, one day) must get the
same tables, or the first frame written fails.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import create_engine, inspect

from epochix.store.sqlite_store import metadata

if TYPE_CHECKING:
    from alembic.config import Config

alembic = pytest.importorskip("alembic")  # a dev dependency; CI has it

ROOT = Path(__file__).resolve().parents[2]


def _columns(url: str) -> dict[str, set[str]]:
    insp = inspect(create_engine(url))
    return {t: {c["name"] for c in insp.get_columns(t)} for t in insp.get_table_names()}


def _config(url: str, output: io.StringIO | None = None) -> Config:
    from alembic.config import Config

    # No ini file: env.py would run logging.config.fileConfig on it, which
    # disables every existing logger for the rest of the test session.
    cfg = Config(output_buffer=output)
    cfg.set_main_option("script_location", str(ROOT / "src" / "epochix" / "store" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def _revisions() -> list[str]:
    from alembic.script import ScriptDirectory

    script = ScriptDirectory.from_config(_config("sqlite://"))
    return [r.revision for r in reversed(list(script.walk_revisions()))]


def test_alembic_head_matches_the_store(tmp_path: Path) -> None:
    from alembic import command

    migrated = f"sqlite:///{tmp_path / 'migrated.db'}"
    cfg = _config(migrated)
    command.upgrade(cfg, "head")

    created = f"sqlite:///{tmp_path / 'created.db'}"
    metadata.create_all(create_engine(created))

    want = _columns(created)
    got = {t: cols for t, cols in _columns(migrated).items() if t != "alembic_version"}
    assert set(got) == set(want), f"tables differ: {set(got) ^ set(want)}"
    for table, cols in want.items():
        assert got[table] == cols, (
            f"{table}: missing {cols - got[table]}, extra {got[table] - cols}"
        )


def test_each_downgrade_restores_the_schema_before_it(tmp_path: Path) -> None:
    """No product command runs a downgrade, and no test had: each step down
    must leave the tables its revision's parent built, and head must be
    reachable again from base."""
    from alembic import command

    revisions = _revisions()
    assert revisions[0] == "0001" and len(revisions) >= 5, revisions

    built: dict[str, dict[str, set[str]]] = {}
    for rev in revisions:
        url = f"sqlite:///{tmp_path / f'up_{rev}.db'}"
        command.upgrade(_config(url), rev)
        built[rev] = {t: c for t, c in _columns(url).items() if t != "alembic_version"}

    url = f"sqlite:///{tmp_path / 'down.db'}"
    cfg = _config(url)
    command.upgrade(cfg, "head")
    for rev in reversed(revisions):
        command.downgrade(cfg, "-1")
        parent = revisions[revisions.index(rev) - 1] if rev != revisions[0] else None
        got = {t: c for t, c in _columns(url).items() if t != "alembic_version"}
        assert got == (built[parent] if parent else {}), f"downgrading {rev}"

    command.upgrade(cfg, "head")
    assert {t: c for t, c in _columns(url).items() if t != "alembic_version"} == built[
        revisions[-1]
    ]


def test_the_migrations_write_their_sql_offline() -> None:
    """`alembic upgrade head --sql` (env.py's offline mode) writes the DDL for
    a database it cannot reach: a CREATE TABLE for every table the store
    uses."""
    from alembic import command

    out = io.StringIO()
    command.upgrade(_config("sqlite://", out), "head", sql=True)
    sql = out.getvalue()
    for table in metadata.tables:
        assert f"CREATE TABLE {table} " in sql, table
