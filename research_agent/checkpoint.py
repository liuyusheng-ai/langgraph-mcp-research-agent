"""Small SQLite checkpoint store for resumable research runs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterator


class SQLiteCheckpointStore:
    _active: set[tuple[object, str]] = set()
    _active_lock = Lock()

    def __init__(self, path: str = "research_checkpoints.db") -> None:
        self.path = path if path == ":memory:" else str(Path(path).resolve())
        self._memory: sqlite3.Connection | None = None
        self._lock = Lock()
        self._expected: dict[str, str | None] = {}
        if path == ":memory:":
            # A private SQLite memory database lives only as long as this connection.
            self._memory = sqlite3.connect(path, check_same_thread=False)
        else:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def running(self, run_id: str, *, resume: bool = False) -> Iterator[dict[str, Any] | None]:
        """Reject a competing worker in this process without locking unrelated runs."""
        key = (self if self._memory is not None else self.path, run_id)
        with self._active_lock:
            if key in self._active:
                raise ValueError("该 run_id 正在执行，请等待结束后再恢复")
            self._active.add(key)
        try:
            raw = self._read(run_id) if resume else None
            self._expected[run_id] = raw
            yield json.loads(raw) if raw is not None else None
        finally:
            self._expected.pop(run_id, None)
            with self._active_lock:
                self._active.remove(key)

    @contextmanager
    def research_lock(self, run_id: str) -> Iterator[None]:
        """Use a separate SQLite lock per run. Process death releases the OS lock."""
        if self._memory is not None:
            yield
            return
        directory = Path(self.path + ".locks")
        directory.mkdir(exist_ok=True)
        lock = directory / (hashlib.sha256(run_id.encode()).hexdigest() + ".db")
        with closing(sqlite3.connect(lock, timeout=0)) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise ValueError("无法锁定检查点，可能正由其他进程检索") from exc
            if self._read(run_id) != self._expected[run_id]:
                raise ValueError("检查点已更新，请重新恢复")
            yield

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._memory is not None:
            with self._lock, self._memory:
                yield self._memory
        else:
            # Connection.__exit__ commits or rolls back but doesn't close the file.
            with closing(sqlite3.connect(self.path)) as connection, connection:
                yield connection

    def close(self) -> None:
        if self._memory is not None:
            with self._lock:
                self._memory.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    run_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def save(self, run_id: str, state: dict[str, Any]) -> None:
        serializable = json.dumps(state, ensure_ascii=False, default=str)
        updated_at = datetime.now(timezone.utc).isoformat()
        guarded = run_id in self._expected
        expected = self._expected.get(run_id)
        with self._connect() as connection:
            if expected is not None:
                # Compare the exact snapshot we read. This needs no schema migration
                # and holds no SQLite write lock during tool calls or model generation.
                cursor = connection.execute(
                    "UPDATE checkpoints SET state_json = ?, updated_at = ? WHERE run_id = ? AND state_json = ?",
                    (serializable, updated_at, run_id, expected),
                )
                if cursor.rowcount == 0:
                    raise ValueError("检查点已被其他进程更新，请重新加载后恢复")
            else:
                cursor = connection.execute(
                    """
                    INSERT INTO checkpoints(run_id, state_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        state_json = excluded.state_json,
                        updated_at = excluded.updated_at
                    WHERE NOT ?
                    """,
                    (run_id, serializable, updated_at, guarded),
                )
                if cursor.rowcount == 0:
                    raise ValueError("run_id 已存在，请使用 --resume 恢复，或指定新的 run_id")
        if guarded:
            self._expected[run_id] = serializable

    def load(self, run_id: str) -> dict[str, Any] | None:
        raw = self._read(run_id)
        return json.loads(raw) if raw is not None else None

    def _read(self, run_id: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT state_json FROM checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
        return row[0] if row else None

