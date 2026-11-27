"""LangGraph checkpoint support for resumable analysis runs.

Per-ticker SQLite databases so concurrent tickers don't contend.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from time import monotonic, sleep

try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ImportError:
    try:
        from langgraph.checkpoint.memory import MemorySaver as SqliteSaver
    except ImportError:
        SqliteSaver = None

from tradingagents.dataflows.symbols import safe_ticker_component

logger = logging.getLogger(__name__)


class CheckpointLockError(RuntimeError):
    """The requested checkpoint is in use and could not be locked immediately."""


@contextmanager
def _file_lock(data_dir: str | Path, filename: str, *, shared: bool):
    import fcntl

    directory = Path(data_dir) / "checkpoint_locks"
    directory.mkdir(parents=True, exist_ok=True)
    # Never unlink these files: another process may already hold the same inode open.
    with (directory / filename).open("a+b") as handle:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CheckpointLockError(f"Checkpoint is in use ({filename}).") from exc
        yield


def _database_lock(data_dir: str | Path, ticker: str, *, shared: bool):
    safe = safe_ticker_component(ticker).upper()
    return _file_lock(data_dir, f"{safe}.db.lock", shared=shared)


@contextmanager
def checkpoint_run_lock(data_dir: str | Path, ticker: str, tid: str):
    """Hold the database shared and one checkpoint thread exclusively."""
    safe = safe_ticker_component(ticker).upper()
    safe_tid = safe_ticker_component(tid)
    with _database_lock(data_dir, safe, shared=True), _file_lock(
        data_dir, f"{safe}.{safe_tid}.lock", shared=False,
    ):
        yield


def _db_path(data_dir: str | Path, ticker: str) -> Path:
    """Return the SQLite checkpoint DB path for a ticker."""
    # Reject ticker values that would escape the checkpoints directory.
    safe = safe_ticker_component(ticker).upper()
    p = Path(data_dir) / "checkpoints"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{safe}.db"


def thread_id(ticker: str, date: str, signature: str = "") -> str:
    """Deterministic thread ID for a ticker+date pair.

    ``signature`` folds in graph-shape-affecting run choices so a resume under a
    different graph can't reuse this checkpoint (#1089); omitting it keeps the
    legacy ID.
    """
    base = f"{ticker.upper()}:{date}"
    if signature:
        base = f"{base}:{signature}"
    return hashlib.sha256(base.encode()).hexdigest()[:16]


def _setup_saver(saver) -> None:
    # Concurrent first opens of a new database can race in SQLite's WAL PRAGMA,
    # which can return SQLITE_BUSY immediately despite the connection timeout.
    deadline = monotonic() + 5
    while True:
        try:
            saver.setup()
            return
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or monotonic() >= deadline:
                raise
            sleep(0.05)


@contextmanager
def get_checkpointer(
    data_dir: str | Path, ticker: str, *, lock_held: bool = False,
) -> Generator[SqliteSaver, None, None]:
    """Context manager yielding a SqliteSaver backed by a per-ticker DB."""
    lock = nullcontext() if lock_held else _database_lock(data_dir, ticker, shared=True)
    with lock, closing(sqlite3.connect(_db_path(data_dir, ticker), check_same_thread=False)) as conn:
        try:
            saver = SqliteSaver(conn)
        except TypeError:
            saver = SqliteSaver()
        if hasattr(saver, "setup"):
            _setup_saver(saver)
        yield saver


def checkpoint_step(data_dir: str | Path, ticker: str, date: str, signature: str = "") -> int | None:
    """Return the step number of the latest checkpoint, or None if none exists."""
    tid = thread_id(ticker, date, signature)
    with _database_lock(data_dir, ticker, shared=True):
        if not _db_path(data_dir, ticker).exists():
            return None
        with get_checkpointer(data_dir, ticker, lock_held=True) as saver:
            cp = saver.get_tuple({"configurable": {"thread_id": tid}})
            return cp.metadata.get("step") if cp is not None else None


def clear_all_checkpoints(data_dir: str | Path) -> int:
    """Remove inactive checkpoint databases and return the number removed."""
    cleared, _ = clear_all_checkpoints_with_skipped(data_dir)
    return cleared


def clear_all_checkpoints_with_skipped(data_dir: str | Path) -> tuple[int, list[str]]:
    """Clear inactive databases and their SQLite sidecars; report active tickers."""
    cp_dir = Path(data_dir) / "checkpoints"
    cleared, skipped = 0, []
    for db in sorted(cp_dir.glob("*.db")):
        try:
            with _database_lock(data_dir, db.stem, shared=False):
                if db.exists():
                    for suffix in ("-wal", "-shm", "-journal"):
                        db.with_name(db.name + suffix).unlink(missing_ok=True)
                    db.unlink()
                    cleared += 1
        except CheckpointLockError:
            skipped.append(db.stem)
            logger.warning("Skipped active checkpoint database for %s.", db.stem)
    return cleared, skipped


def clear_checkpoint(
    data_dir: str | Path, ticker: str, date: str, signature: str = "", *, lock_held: bool = False,
) -> None:
    """Remove checkpoint for a specific ticker+date by deleting the thread's rows."""
    tid = thread_id(ticker, date, signature)
    lock = nullcontext() if lock_held else checkpoint_run_lock(data_dir, ticker, tid)
    with lock:
        db = _db_path(data_dir, ticker)
        if not db.exists():
            return
        with closing(sqlite3.connect(db)) as conn, conn:
            tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if "writes" in tables:
                conn.execute("DELETE FROM writes WHERE thread_id = ?", (tid,))
            if "checkpoints" in tables:
                conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (tid,))
