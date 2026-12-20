from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
    literal_column,
)
from sqlalchemy.engine import Connection, Engine

from epochix.enums import Grade, TaskType
from epochix.models import MetricEvent, Milestone, Run, StoryFrame

logger = logging.getLogger(__name__)

metadata = MetaData()

runs_table = Table(
    "runs",
    metadata,
    Column("id", String, primary_key=True),
    Column("name", String),
    Column("task_type", String, nullable=False),
    Column("started_at", DateTime, nullable=False),
    Column("finished_at", DateTime),
    Column("primary_metric", String, nullable=False),
    Column("framework", String),
    Column("parser_used", String),
    Column("total_epochs", Integer),
    Column("final_grade", String),
    Column("story_summary", Text),
    Column("config_json", Text),
)

metric_events_table = Table(
    "metric_events",
    metadata,
    Column("run_id", String, ForeignKey("runs.id"), nullable=False, primary_key=True),
    Column("seq", Integer, nullable=False, primary_key=True),
    # A single log line often carries several metrics (e.g. loss, acc, val_loss,
    # val_acc) which all share the line's seq. Include the canonical key in the
    # primary key so every metric on a line is stored instead of only the first.
    Column("canonical_key", String, nullable=False, primary_key=True),
    Column("ts", DateTime, nullable=False),
    Column("epoch", Float),
    Column("step", Integer),
    Column("raw_key", String, nullable=False),
    Column("value", Float, nullable=False),
    Column("unit", String),
)

story_frames_table = Table(
    "story_frames",
    metadata,
    Column("run_id", String, ForeignKey("runs.id"), nullable=False, primary_key=True),
    Column("seq", Integer, nullable=False, primary_key=True),
    Column("epoch", Float),
    Column("progress", Float),
    Column("phase", String),
    Column("grade", String),
    Column("primary_value", Float),
    # The canonical key primary_value was measured from. Early frames can
    # predate task detection and carry a different metric than the run's final
    # primary; without this the dashboard formatted them with the wrong one.
    Column("primary_key", String),
    # The task the frame was told under. Frames read back as CUSTOM whatever
    # the run was, so every export and API consumer of frames saw "custom".
    Column("task_type", String),
    Column("confidence", Float),
    # Why the frame's letter deserves less weight (few readings, still
    # improving) — or NULL. See story_engine.grade.grade_note.
    Column("grade_note", String),
    # How the letter was reached: "thresholds", "improvement", or NULL.
    Column("grade_basis", String),
    # What the epoch column counts: "epoch", "step", "iteration", "round", or
    # NULL where it is empty and on frames stored before this was recorded.
    Column("counter", String),
    Column("narrative", Text),
    Column("metaphor_json", Text),
    Column("skill_json", Text),
    Column("warnings_json", Text),
)

milestones_table = Table(
    "milestones",
    metadata,
    Column("run_id", String, ForeignKey("runs.id"), nullable=False, primary_key=True),
    Column("seq", Integer, nullable=False, primary_key=True),
    Column("kind", String, nullable=False, primary_key=True),
    Column("epoch", Float),
    Column("value", Float),
    Column("message", Text),
)

raw_lines_table = Table(
    "raw_lines",
    metadata,
    Column("run_id", String, ForeignKey("runs.id"), nullable=False, primary_key=True),
    Column("seq", Integer, nullable=False, primary_key=True),
    Column("ts", DateTime, nullable=False),
    Column("text", Text, nullable=False),
)

Index("idx_metric_run_epoch", metric_events_table.c.run_id, metric_events_table.c.epoch)
Index("idx_metric_run_key", metric_events_table.c.run_id, metric_events_table.c.canonical_key)


def _insert_milestones(conn: Connection, milestones: list[Milestone]) -> None:
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

    for ms in milestones:
        conn.execute(
            sqlite_insert(milestones_table).on_conflict_do_nothing(),
            {
                "run_id": ms.run_id,
                "seq": ms.seq,
                "kind": ms.kind,
                "epoch": ms.epoch,
                "value": ms.value,
                "message": ms.message,
            },
        )


# How long a new connection keeps trying to switch a new database to WAL
# while another connection is switching it. Matches sqlite3's own 5 s timeout.
_WAL_SWITCH_TRIES = 250
_WAL_SWITCH_PAUSE_S = 0.02


def _configure_sqlite(conn: Any, _record: Any) -> None:  # noqa: ANN401
    _use_wal(conn)
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA journal_size_limit=67108864")  # 64 MB
    conn.execute("PRAGMA foreign_keys=ON")


def _use_wal(conn: Any) -> None:  # noqa: ANN401
    """Switch the database to WAL, waiting out another connection doing the same.

    The switch needs an exclusive lock. Two connections that both hold the read
    lock and want it cannot both wait, so SQLite answers "database is locked" at
    once rather than calling the busy handler: several stores opening one new
    file together failed this way. The mode is stored in the file, so only the
    first switch contends; once it is WAL the pragma takes no lock.
    """
    for attempt in range(_WAL_SWITCH_TRIES):
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or attempt == _WAL_SWITCH_TRIES - 1:
                raise
            time.sleep(_WAL_SWITCH_PAUSE_S)


# Copy statement for the metric_events primary-key migration below. Written
# out in full: column names cannot be bound as query parameters, so building
# this string from a variable is the one shape that could turn a schema change
# into SQL injection.
_MIGRATE_COPY_SQL = (
    "INSERT OR IGNORE INTO metric_events "
    "(run_id, seq, ts, epoch, step, canonical_key, raw_key, value, unit) "
    "SELECT run_id, seq, ts, epoch, step, canonical_key, raw_key, value, unit "
    "FROM _metric_events_old"
)


class RunStore:
    def __init__(self, db_path: str = ":memory:") -> None:
        if db_path == ":memory:":
            # Use StaticPool + check_same_thread=False so the single in-memory
            # database is shared across all threads (required for testing with
            # TestClient, which runs the ASGI app in a separate thread).
            from sqlalchemy.pool import StaticPool

            self._engine: Engine = create_engine(
                "sqlite:///:memory:",
                echo=False,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
        else:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(f"sqlite:///{db_path}", echo=False)
        event.listen(self._engine, "connect", _configure_sqlite)
        self._create_tables()
        self._heal_metric_events_pk()
        self._add_missing_columns()

    def _create_tables(self) -> None:
        """Create the tables a database lacks, holding SQLite's write lock.

        ``create_all`` checks for each table and then creates it, so two stores
        opening a new file at once both found no tables, and the second failed
        with "table runs already exists" (the notebook's server and a reader of
        the same runs.db did, on CI). BEGIN IMMEDIATE takes the write lock
        before the check: the second store waits, then finds the tables.
        """
        with self._engine.connect() as conn:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            metadata.create_all(conn)
            conn.commit()

    def _add_missing_columns(self) -> None:
        """Additively backfill columns added after a database was created.

        Nullable columns only, so a plain ALTER TABLE is enough — no rebuild and
        no data loss. Frames written before the column existed simply read back
        as ``primary_metric=None``, which the dashboard already falls back on.
        """
        raw = self._engine.raw_connection()
        try:
            cur = raw.cursor()
            for table, column, ddl in (
                ("story_frames", "primary_key", "TEXT"),
                ("story_frames", "task_type", "TEXT"),
                ("story_frames", "grade_note", "TEXT"),
                ("story_frames", "grade_basis", "TEXT"),
                ("story_frames", "counter", "TEXT"),
            ):
                info = cur.execute(f"PRAGMA table_info({table})").fetchall()
                if not info:
                    continue  # created fresh with the current schema
                if column in {row[1] for row in info}:
                    continue
                logger.info("Adding %s.%s to an existing database", table, column)
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
            raw.commit()
        finally:
            raw.close()

    def _heal_metric_events_pk(self) -> None:
        """Upgrade pre-0.1 databases in place.

        Early schemas keyed ``metric_events`` on ``(run_id, seq)`` only, so the
        several metrics emitted on a single log line (loss, acc, val_loss, …)
        collided and all but the first were silently dropped on insert. The
        primary key now includes ``canonical_key``; rebuild the table if an old
        database is opened so existing users get the fix automatically.

        Foreign-key enforcement is disabled for the rebuild (standard SQLite
        table-migration practice) so the copy can't fail on legacy rows.
        """
        new_ddl = (
            "CREATE TABLE metric_events ("
            " run_id TEXT NOT NULL REFERENCES runs(id),"
            " seq INTEGER NOT NULL,"
            " canonical_key TEXT NOT NULL,"
            " ts TIMESTAMP NOT NULL,"
            " epoch FLOAT, step INTEGER,"
            " raw_key TEXT NOT NULL, value FLOAT NOT NULL, unit TEXT,"
            " PRIMARY KEY (run_id, seq, canonical_key))"
        )

        raw = self._engine.raw_connection()
        try:
            cur = raw.cursor()
            info = cur.execute("PRAGMA table_info(metric_events)").fetchall()
            if not info:
                return  # table will be created fresh with the correct schema
            pk_cols = {row[1] for row in info if row[5]}  # row[5] = pk position (>0)
            if "canonical_key" in pk_cols:
                return  # already migrated / fresh DB

            logger.info("Migrating metric_events to composite PK (adds canonical_key)…")
            cur.execute("PRAGMA foreign_keys=OFF")
            cur.execute("ALTER TABLE metric_events RENAME TO _metric_events_old")
            cur.execute("DROP INDEX IF EXISTS idx_metric_run_epoch")
            cur.execute("DROP INDEX IF EXISTS idx_metric_run_key")
            cur.execute(new_ddl)
            cur.execute("CREATE INDEX idx_metric_run_epoch ON metric_events (run_id, epoch)")
            cur.execute("CREATE INDEX idx_metric_run_key ON metric_events (run_id, canonical_key)")
            # Spelled out rather than interpolated from a `cols` variable.
            # Column names cannot be bound as parameters, so interpolating
            # here would be a real injection site the moment the source of
            # those names changed; the literal removes the question instead
            # of answering it in a comment.
            cur.execute(_MIGRATE_COPY_SQL)
            cur.execute("DROP TABLE _metric_events_old")
            raw.commit()
            cur.execute("PRAGMA foreign_keys=ON")
        finally:
            raw.close()

    # ------------------------------------------------------------------ runs

    def create_run(self, run: Run) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                runs_table.insert(),
                {
                    "id": run.id,
                    "name": run.name,
                    "task_type": run.task_type.value,
                    "started_at": run.started_at,
                    "finished_at": run.finished_at,
                    "primary_metric": run.primary_metric,
                    "framework": run.framework_detected,
                    "parser_used": run.parser_used,
                    "total_epochs": run.total_epochs_est,
                    "final_grade": run.final_grade.value if run.final_grade else None,
                    "story_summary": run.story_summary,
                    "config_json": json.dumps(run.config),
                },
            )

    def finish_run(
        self,
        run_id: str,
        final_grade: Grade | None,
        story_summary: str | None,
        finished_at: datetime | None = None,
        task_type: TaskType | None = None,
        parser_used: str | None = None,
        primary_metric: str | None = None,
    ) -> None:
        """Mark a run finished and persist its final summary fields.

        Optional ``task_type`` / ``parser_used`` / ``primary_metric`` overrides
        let the pipeline write back values discovered DURING the run (the
        engine's auto-detected task type, the parser that actually claimed
        the log, the engine's effective primary metric) — without these the
        DB row would keep the placeholder values set at run creation.
        """
        values: dict[str, Any] = {
            "finished_at": finished_at or datetime.now(tz=UTC),
            "final_grade": final_grade.value if final_grade else None,
            "story_summary": story_summary,
        }
        if task_type is not None:
            values["task_type"] = task_type.value
        if parser_used is not None:
            values["parser_used"] = parser_used
        if primary_metric is not None:
            values["primary_metric"] = primary_metric
        with self._engine.begin() as conn:
            conn.execute(runs_table.update().where(runs_table.c.id == run_id).values(**values))

    def update_run_identity(
        self,
        run_id: str,
        *,
        task_type: TaskType,
        parser_used: str,
        primary_metric: str,
    ) -> None:
        """Write what the run has turned out to be, while it is still running.

        A run is created before any of these is known, and finish_run wrote
        them only at end of stream — which a live run never reaches. Until
        then its record said `val_loss` and parser `unknown`, and the
        dashboard drew a live run's validation accuracy as an inverted
        "val loss" curve for its whole life.
        """
        with self._engine.begin() as conn:
            conn.execute(
                runs_table.update()
                .where(runs_table.c.id == run_id)
                .values(
                    task_type=task_type.value,
                    parser_used=parser_used,
                    primary_metric=primary_metric,
                )
            )

    def update_run_summary(
        self,
        run_id: str,
        *,
        final_grade: Grade | None = None,
        story_summary: str | None = None,
        task_type: TaskType | None = None,
        primary_metric: str | None = None,
    ) -> None:
        """Refresh a run's summary fields WITHOUT marking it finished.

        ``finish_run`` stamps ``finished_at``, which is wrong while events are
        still arriving. Runs pushed through ``POST /runs/{id}/event`` — the
        path the VS Code extension uses — had no other way to write these back,
        so every such run kept the placeholders set at creation: no grade, task
        ``custom``, and a primary metric that was never actually sent. The
        frames were right; the row a user browses in ``epochix list`` was not.

        Called per frame, so the summary is correct as the run progresses
        rather than only once something declares it over.
        """
        values: dict[str, Any] = {}
        if final_grade is not None:
            values["final_grade"] = final_grade.value
        if story_summary is not None:
            values["story_summary"] = story_summary
        if task_type is not None:
            values["task_type"] = task_type.value
        if primary_metric is not None:
            values["primary_metric"] = primary_metric
        if not values:
            return
        with self._engine.begin() as conn:
            conn.execute(runs_table.update().where(runs_table.c.id == run_id).values(**values))

    def get_run(self, run_id: str) -> Run | None:
        with self._engine.connect() as conn:
            row = conn.execute(runs_table.select().where(runs_table.c.id == run_id)).fetchone()
        if row is None:
            return None
        return self._row_to_run(row)

    def list_runs(self, limit: int | None = 100) -> list[Run]:
        """Runs newest first; ``limit=None`` for all of them."""
        with self._engine.connect() as conn:
            rows = conn.execute(
                runs_table.select().order_by(runs_table.c.started_at.desc()).limit(limit)
            ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def update_run_config(self, run_id: str, config: dict[str, Any]) -> None:
        """Persist an updated config dict for a run (e.g. to store architecture)."""
        with self._engine.begin() as conn:
            conn.execute(
                runs_table.update()
                .where(runs_table.c.id == run_id)
                .values(config_json=json.dumps(config))
            )

    def delete_run(self, run_id: str) -> None:
        with self._engine.begin() as conn:
            for tbl in (raw_lines_table, milestones_table, story_frames_table, metric_events_table):
                conn.execute(tbl.delete().where(tbl.c.run_id == run_id))
            conn.execute(runs_table.delete().where(runs_table.c.id == run_id))

    # --------------------------------------------------------- metric events

    def append_metric_event(self, event: MetricEvent) -> None:
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        with self._engine.begin() as conn:
            conn.execute(
                sqlite_insert(metric_events_table).on_conflict_do_nothing(),
                {
                    "run_id": event.run_id,
                    "seq": event.seq,
                    "ts": event.timestamp,
                    "epoch": event.epoch,
                    "step": event.step,
                    "canonical_key": event.canonical_key,
                    "raw_key": event.raw_key,
                    "value": event.value,
                    "unit": event.unit,
                },
            )

    def get_metric_events(self, run_id: str) -> list[MetricEvent]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                metric_events_table.select()
                .where(metric_events_table.c.run_id == run_id)
                .order_by(metric_events_table.c.seq)
            ).fetchall()
        result = []
        for r in rows:
            result.append(
                MetricEvent(
                    run_id=r.run_id,
                    seq=r.seq,
                    timestamp=r.ts
                    if isinstance(r.ts, datetime)
                    else datetime.fromisoformat(str(r.ts)),
                    epoch=r.epoch,
                    step=r.step,
                    canonical_key=r.canonical_key,
                    raw_key=r.raw_key,
                    value=r.value,
                    unit=r.unit,
                )
            )
        return result

    # ---------------------------------------------------------- story frames

    def append_story_frame(self, frame: StoryFrame) -> None:
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        with self._engine.begin() as conn:
            conn.execute(
                sqlite_insert(story_frames_table).on_conflict_do_nothing(),
                {
                    "run_id": frame.run_id,
                    "seq": frame.seq,
                    "epoch": frame.epoch,
                    "progress": frame.progress,
                    "phase": frame.phase.value,
                    "grade": frame.grade.value,
                    "primary_value": frame.primary_metric_value,
                    "primary_key": frame.primary_metric,
                    "task_type": frame.task_type.value,
                    "confidence": frame.confidence,
                    "grade_note": frame.grade_note,
                    "grade_basis": frame.grade_basis,
                    "counter": frame.counter,
                    "narrative": frame.narrative,
                    "metaphor_json": json.dumps([m.model_dump() for m in frame.metaphor_cards]),
                    "skill_json": json.dumps(frame.skill_dimensions),
                    "warnings_json": json.dumps([w.model_dump() for w in frame.warnings]),
                },
            )
            _insert_milestones(conn, frame.milestones)

    def append_milestones(self, milestones: list[Milestone]) -> None:
        """Store milestones that belong to no frame: the ones a run ends with.

        ``biggest_jump`` and ``training_complete`` (or ``training_stopped``)
        are only known when the stream ends, and were published to an open
        page and never stored, so no report and no page opened later had them.
        """
        if not milestones:
            return
        with self._engine.begin() as conn:
            _insert_milestones(conn, milestones)

    def get_milestones(self, run_id: str) -> list[Milestone]:
        """Every milestone of a run, in the order the run reached them."""
        with self._engine.connect() as conn:
            rows = conn.execute(
                milestones_table.select()
                .where(milestones_table.c.run_id == run_id)
                .order_by(milestones_table.c.seq, literal_column("rowid"))
            ).fetchall()
        return [
            Milestone(
                run_id=r.run_id,
                seq=r.seq,
                kind=r.kind,
                epoch=r.epoch,
                value=r.value,
                message=r.message or "",
            )
            for r in rows
        ]

    def get_story_frames(self, run_id: str) -> list[StoryFrame]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                story_frames_table.select()
                .where(story_frames_table.c.run_id == run_id)
                .order_by(story_frames_table.c.seq)
            ).fetchall()
        # A frame's milestones are stored beside it, keyed by its seq. They were
        # written and never read: every frame came back with none, so a page
        # opened on a run, and every report, showed no milestones at all.
        by_seq: dict[int, list[Milestone]] = {}
        for ms in self.get_milestones(run_id):
            by_seq.setdefault(ms.seq, []).append(ms)
        from epochix.enums import Grade, Phase
        from epochix.models import MetaphorCard, Warning

        run_task = TaskType.CUSTOM
        if rows and any(r.task_type is None for r in rows):
            run = self.get_run(run_id)
            if run is not None:
                run_task = run.task_type

        result = []
        for r in rows:
            result.append(
                StoryFrame(
                    run_id=r.run_id,
                    seq=r.seq,
                    epoch=r.epoch,
                    progress=r.progress or 0.0,
                    phase=Phase(r.phase),
                    grade=Grade(r.grade),
                    primary_metric_value=r.primary_value,
                    primary_metric=r.primary_key,
                    confidence=r.confidence or 0.0,
                    grade_note=r.grade_note,
                    grade_basis=r.grade_basis,
                    counter=r.counter,
                    narrative=r.narrative or "",
                    metaphor_cards=[MetaphorCard(**m) for m in json.loads(r.metaphor_json or "[]")],
                    skill_dimensions=json.loads(r.skill_json or "{}"),
                    warnings=[Warning(**w) for w in json.loads(r.warnings_json or "[]")],
                    milestones=by_seq.get(r.seq, []),
                    # Frames stored before the column existed take the run's task.
                    task_type=TaskType(r.task_type) if r.task_type else run_task,
                )
            )
        return result

    # --------------------------------------------------------------- raw lines

    def append_raw_line(self, run_id: str, seq: int, ts: datetime, text: str) -> None:
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        with self._engine.begin() as conn:
            conn.execute(
                sqlite_insert(raw_lines_table).on_conflict_do_nothing(),
                {
                    "run_id": run_id,
                    "seq": seq,
                    "ts": ts,
                    "text": text,
                },
            )

    def get_raw_lines(self, run_id: str) -> list[str]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                raw_lines_table.select()
                .where(raw_lines_table.c.run_id == run_id)
                .order_by(raw_lines_table.c.seq)
            ).fetchall()
        return [r.text for r in rows]

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _row_to_run(row: Any) -> Run:  # noqa: ANN401
        return Run(
            id=row.id,
            name=row.name,
            task_type=TaskType(row.task_type),
            started_at=row.started_at
            if isinstance(row.started_at, datetime)
            else datetime.fromisoformat(str(row.started_at)),
            finished_at=row.finished_at,
            primary_metric=row.primary_metric,
            framework_detected=row.framework,
            parser_used=row.parser_used or "unknown",
            total_epochs_est=row.total_epochs,
            final_grade=Grade(row.final_grade) if row.final_grade else None,
            story_summary=row.story_summary,
            config=json.loads(row.config_json or "{}"),
        )
