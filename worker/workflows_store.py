"""Persistent SQLite store for direct workflow idempotency, budget ledger, checkpoints, leases, and cancellation."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import socket
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar


class IdempotencyConflictError(Exception):
    """Raised when an idempotency key or resume payload conflicts with the original mission."""


class MissionCancelledError(Exception):
    """Raised when attempting to execute or finalize a cancelled mission."""


class InsufficientBudgetError(Exception):
    """Raised when the user's authorized budget is insufficient."""


class MissionNotFoundError(Exception):
    """Raised when a mission does not exist or does not belong to the user."""


class StaleRunError(Exception):
    """Raised when a superseded run_id attempts to mutate or finalize a mission."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _default_lease_seconds() -> float:
    return max(0.1, float(os.getenv("MTUMISHI_WORKFLOW_LEASE_SECONDS", "120")))


def _make_lease_owner() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def _lease_expiry_iso(lease_seconds: Optional[float] = None) -> str:
    secs = max(0.1, float(lease_seconds)) if lease_seconds is not None else _default_lease_seconds()
    return (_utc_now() + timedelta(seconds=secs)).isoformat()


def get_workflow_db_path() -> str:
    env_path = os.getenv("MTUMISHI_WORKFLOW_DB")
    if env_path:
        Path(env_path).parent.mkdir(parents=True, exist_ok=True)
        return env_path
    default_path = Path(tempfile.gettempdir()) / "mtumishi_workflows.db"
    default_path.parent.mkdir(parents=True, exist_ok=True)
    return str(default_path)


def canonical_workflow_fingerprint(payload: Dict[str, Any]) -> str:
    clean = {
        "workflow_id": payload.get("workflow_id"),
        "workflow_version": payload.get("workflow_version"),
        "mode": payload.get("mode"),
        "project_id": payload.get("project_id") or "default",
        "geometry": payload.get("geometry"),
        "crs": payload.get("crs"),
        "zone_origin": payload.get("zone_origin"),
        "params": payload.get("params") or {},
        "outputs": sorted(payload.get("outputs") or []),
    }
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode("utf-8")).hexdigest()


_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: set[str] = set()
_T = TypeVar("_T")


def _connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = str(Path(db_path or get_workflow_db_path()).resolve())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")

    if path not in _INITIALIZED_DBS:
        with _INIT_LOCK:
            if path not in _INITIALIZED_DBS:
                lock_file = Path(f"{path}.init.lock")
                with open(lock_file, "w", encoding="utf-8") as lf:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                    try:
                        mode_row = conn.execute("PRAGMA journal_mode").fetchone()
                        if not mode_row or str(mode_row[0]).lower() != "wal":
                            conn.execute("PRAGMA journal_mode = WAL")
                        _ensure_schema(conn)
                        conn.commit()
                        _INITIALIZED_DBS.add(path)
                    finally:
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return conn


def _run_tx(db_path: Optional[str], fn: Callable[[sqlite3.Connection], _T], *, write: bool = True) -> _T:
    """Execute a short SQLite transaction with bounded retries on transient lock contention."""
    max_attempts = 12
    for attempt in range(max_attempts):
        try:
            with closing(_connect(db_path)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                return fn(conn)
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt + 1 < max_attempts:
                time.sleep(0.01 * (attempt + 1) + random.uniform(0.0, 0.015))
                continue
            raise


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS workflow_missions (
            mission_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            input_fingerprint TEXT NOT NULL,
            workflow_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            status TEXT NOT NULL,
            estimated_units INTEGER NOT NULL,
            reserved_units INTEGER NOT NULL,
            consumed_units INTEGER NOT NULL DEFAULT 0,
            refunded_units INTEGER NOT NULL DEFAULT 0,
            checkpoints_completed INTEGER NOT NULL DEFAULT 0,
            progress_events_json TEXT NOT NULL DEFAULT '[]',
            result_json TEXT,
            error_detail TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(user_id, project_id, idempotency_key)
        );
        CREATE TABLE IF NOT EXISTS workflow_attempts (
            run_id TEXT PRIMARY KEY,
            mission_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            status TEXT NOT NULL,
            reserved_units INTEGER NOT NULL,
            consumed_units INTEGER NOT NULL DEFAULT 0,
            refunded_units INTEGER NOT NULL DEFAULT 0,
            lease_owner TEXT,
            lease_expires_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS workflow_user_budgets (
            user_id TEXT PRIMARY KEY,
            authorized_units INTEGER NOT NULL,
            reserved_units INTEGER NOT NULL DEFAULT 0,
            consumed_units INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS workflow_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mission_id TEXT NOT NULL,
            run_id TEXT,
            user_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            action TEXT NOT NULL,
            units INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS workflow_unit_consumptions (
            mission_id TEXT NOT NULL,
            unit_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            units INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY(mission_id, unit_id)
        );
        CREATE TABLE IF NOT EXISTS mission_cancellations (
            owner_scope TEXT NOT NULL,
            project_scope TEXT NOT NULL,
            mission_id TEXT NOT NULL,
            cancelled_at TEXT NOT NULL,
            PRIMARY KEY(owner_scope, project_scope, mission_id)
        );
        """
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(workflow_attempts)").fetchall()}
    if "lease_owner" not in cols:
        conn.execute("ALTER TABLE workflow_attempts ADD COLUMN lease_owner TEXT")
    if "lease_expires_at" not in cols:
        conn.execute("ALTER TABLE workflow_attempts ADD COLUMN lease_expires_at TEXT")


def _sync_user_reserved_units(conn: sqlite3.Connection, user_id: str, now: str) -> None:
    """Recompute active reserved units from active attempts so concurrent missions never drift."""
    row = conn.execute(
        """
        SELECT COALESCE(SUM(reserved_units), 0) AS active_reserved
        FROM workflow_attempts
        WHERE user_id = ? AND status IN ('reserved', 'running')
        """,
        (user_id,),
    ).fetchone()
    active_reserved = int(row["active_reserved"]) if row else 0
    conn.execute(
        """
        UPDATE workflow_user_budgets
        SET reserved_units = ?, updated_at = ?
        WHERE user_id = ?
        """,
        (active_reserved, now, user_id),
    )


def _ensure_user_budget(conn: sqlite3.Connection, user_id: str, default_units: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM workflow_user_budgets WHERE user_id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        now = _utc_now_iso()
        conn.execute(
            """
            INSERT INTO workflow_user_budgets (user_id, authorized_units, reserved_units, consumed_units, updated_at)
            VALUES (?, ?, 0, 0, ?)
            """,
            (user_id, max(0, int(default_units)), now),
        )
        row = conn.execute(
            "SELECT * FROM workflow_user_budgets WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return row


def set_user_budget(user_id: str, authorized_units: int, db_path: Optional[str] = None) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        now = _utc_now_iso()
        conn.execute(
            """
            INSERT INTO workflow_user_budgets (user_id, authorized_units, reserved_units, consumed_units, updated_at)
            VALUES (?, ?, 0, 0, ?)
            ON CONFLICT(user_id) DO UPDATE SET authorized_units = excluded.authorized_units, updated_at = excluded.updated_at
            """,
            (user_id, max(0, int(authorized_units)), now),
        )


def get_user_budget_snapshot(user_id: str, default_units: int = 12, db_path: Optional[str] = None) -> Dict[str, int]:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = _ensure_user_budget(conn, user_id, default_units)
        remaining = max(0, int(row["authorized_units"]) - int(row["reserved_units"]) - int(row["consumed_units"]))
        return {
            "authorized_units": int(row["authorized_units"]),
            "reserved_units": int(row["reserved_units"]),
            "consumed_units": int(row["consumed_units"]),
            "remaining_units": remaining,
        }


def get_ledger_entries(mission_id: Optional[str] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    with closing(_connect(db_path)) as conn:
        if mission_id:
            rows = conn.execute(
                "SELECT * FROM workflow_ledger WHERE mission_id = ? ORDER BY id ASC",
                (mission_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM workflow_ledger ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["progress_events"] = json.loads(d.pop("progress_events_json") or "[]")
    raw_res = d.pop("result_json", None)
    d["result"] = json.loads(raw_res) if raw_res else None
    return d


def _is_lease_expired(attempt: Optional[sqlite3.Row], now_iso: str) -> bool:
    if attempt is None:
        return True
    exp = attempt["lease_expires_at"]
    if not exp:
        return False
    return exp <= now_iso


def _close_expired_attempts(conn: sqlite3.Connection, mission_id: str, user_id: str, project_id: str, now_iso: str) -> None:
    stale_attempts = conn.execute(
        "SELECT * FROM workflow_attempts WHERE mission_id = ? AND status IN ('reserved', 'running')",
        (mission_id,),
    ).fetchall()
    for att in stale_attempts:
        att_refund = max(0, int(att["reserved_units"]))
        conn.execute(
            """
            UPDATE workflow_attempts
            SET status = 'failed', refunded_units = ?, updated_at = ?
            WHERE run_id = ?
            """,
            (att_refund, now_iso, att["run_id"]),
        )
        if att_refund > 0:
            conn.execute(
                """
                INSERT INTO workflow_ledger (mission_id, run_id, user_id, project_id, action, units, created_at)
                VALUES (?, ?, ?, ?, 'refund', ?, ?)
                """,
                (mission_id, att["run_id"], user_id, project_id, att_refund, now_iso),
            )
    _sync_user_reserved_units(conn, user_id, now_iso)


def reserve_or_get_mission(
    *,
    user_id: str,
    project_id: str,
    idempotency_key: str,
    input_fingerprint: str,
    workflow_id: str,
    estimated_units: int,
    default_budget: int,
    lease_seconds: Optional[int] = None,
    lease_owner: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Atomically reserve budget for a new mission or return existing mission for the same idempotency key."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            """
            SELECT * FROM workflow_missions
            WHERE user_id = ? AND project_id = ? AND idempotency_key = ?
            """,
            (user_id, project_id, idempotency_key),
        ).fetchone()

        if existing is not None:
            if existing["input_fingerprint"] != input_fingerprint:
                raise IdempotencyConflictError(
                    "Conflit d’idempotence : cette clé a déjà été utilisée avec des données ou paramètres différents."
                )
            status = existing["status"]
            if status == "cancelled":
                raise MissionCancelledError("Cette mission a été annulée.")
            if status == "completed":
                return "replay", _row_to_dict(existing)
            if status in ("reserved", "running"):
                return "in_flight", _row_to_dict(existing)
            if status == "failed":
                return "failed", _row_to_dict(existing)

        budget_row = _ensure_user_budget(conn, user_id, default_budget)
        available = (
            int(budget_row["authorized_units"])
            - int(budget_row["reserved_units"])
            - int(budget_row["consumed_units"])
        )
        if estimated_units > available:
            raise InsufficientBudgetError(
                f"Budget insuffisant : {estimated_units} unité(s) requise(s), {available} disponible(s)."
            )

        now = _utc_now_iso()
        mission_id = str(uuid.uuid4())
        run_id = str(uuid.uuid4())
        owner = lease_owner or _make_lease_owner()
        expires_at = _lease_expiry_iso(lease_seconds)
        initial_events = [{"step": "reserved", "label": f"Budget réservé ({estimated_units} unité(s))", "at": now}]

        conn.execute(
            """
            INSERT INTO workflow_attempts (
                run_id, mission_id, user_id, project_id, status, reserved_units,
                consumed_units, refunded_units, lease_owner, lease_expires_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'reserved', ?, 0, 0, ?, ?, ?, ?)
            """,
            (run_id, mission_id, user_id, project_id, estimated_units, owner, expires_at, now, now),
        )
        _sync_user_reserved_units(conn, user_id, now)
        conn.execute(
            """
            INSERT INTO workflow_missions (
                mission_id, user_id, project_id, idempotency_key, input_fingerprint,
                workflow_id, run_id, status, estimated_units, reserved_units,
                consumed_units, refunded_units, checkpoints_completed, progress_events_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved', ?, ?, 0, 0, 0, ?, ?, ?)
            """,
            (
                mission_id, user_id, project_id, idempotency_key, input_fingerprint,
                workflow_id, run_id, estimated_units, estimated_units,
                json.dumps(initial_events), now, now,
            ),
        )
        conn.execute(
            """
            INSERT INTO workflow_ledger (mission_id, run_id, user_id, project_id, action, units, created_at)
            VALUES (?, ?, ?, ?, 'reserve', ?, ?)
            """,
            (mission_id, run_id, user_id, project_id, estimated_units, now),
        )
        created = conn.execute(
            "SELECT * FROM workflow_missions WHERE mission_id = ?",
            (mission_id,),
        ).fetchone()
        out = _row_to_dict(created)
        out["lease_owner"] = owner
        return "execute", out


def renew_attempt_lease(
    mission_id: str,
    run_id: str,
    *,
    lease_owner: Optional[str] = None,
    lease_seconds: Optional[float] = None,
    db_path: Optional[str] = None,
) -> bool:
    """Extend the lease for an active run_id & owner; returns False if lost, cancelled, or superseded."""
    def _tx(conn: sqlite3.Connection) -> bool:
        row = conn.execute("SELECT run_id, status FROM workflow_missions WHERE mission_id = ?", (mission_id,)).fetchone()
        if row is None or row["status"] == "cancelled" or row["run_id"] != run_id:
            return False
        attempt = conn.execute(
            "SELECT status, lease_owner FROM workflow_attempts WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if attempt is None or attempt["status"] not in ("reserved", "running"):
            return False
        if lease_owner is not None and attempt["lease_owner"] != lease_owner:
            return False
        now = _utc_now_iso()
        expires_at = _lease_expiry_iso(lease_seconds)
        res = conn.execute(
            """
            UPDATE workflow_attempts
            SET lease_expires_at = ?, updated_at = ?
            WHERE run_id = ? AND status IN ('reserved', 'running')
            """,
            (expires_at, now, run_id),
        )
        return res.rowcount > 0
    return _run_tx(db_path, _tx)


def mark_mission_running(
    mission_id: str,
    event: Optional[Dict[str, Any]] = None,
    *,
    run_id: Optional[str] = None,
    lease_seconds: Optional[int] = None,
    db_path: Optional[str] = None,
) -> bool:
    """Transition a reserved mission/attempt to running and refresh its lease."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT run_id, status, progress_events_json FROM workflow_missions WHERE mission_id = ?",
            (mission_id,),
        ).fetchone()
        if row is None or row["status"] == "cancelled":
            return False
        if run_id is not None and row["run_id"] != run_id:
            return False
        events = json.loads(row["progress_events_json"] or "[]")
        if event:
            events.append(event)
        now = _utc_now_iso()
        expires_at = _lease_expiry_iso(lease_seconds)
        conn.execute(
            """
            UPDATE workflow_missions
            SET status = 'running', progress_events_json = ?, updated_at = ?
            WHERE mission_id = ? AND status != 'cancelled'
            """,
            (json.dumps(events), now, mission_id),
        )
        conn.execute(
            """
            UPDATE workflow_attempts
            SET status = 'running', lease_expires_at = ?, updated_at = ?
            WHERE run_id = ? AND status = 'reserved'
            """,
            (expires_at, now, row["run_id"]),
        )
        return True


def record_mission_progress(
    mission_id: str,
    *,
    run_id: Optional[str] = None,
    checkpoints_completed: Optional[int] = None,
    event: Optional[Dict[str, Any]] = None,
    lease_seconds: Optional[int] = None,
    db_path: Optional[str] = None,
) -> bool:
    """Record tile/step progress and renew lease; returns False if cancelled or superseded."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT run_id, status, checkpoints_completed, progress_events_json FROM workflow_missions WHERE mission_id = ?",
            (mission_id,),
        ).fetchone()
        if row is None or row["status"] == "cancelled":
            return False
        if run_id is not None and row["run_id"] != run_id:
            return False
        events = json.loads(row["progress_events_json"] or "[]")
        if event:
            events.append(event)
        cp = int(checkpoints_completed) if checkpoints_completed is not None else int(row["checkpoints_completed"])
        now = _utc_now_iso()
        expires_at = _lease_expiry_iso(lease_seconds)
        conn.execute(
            """
            UPDATE workflow_missions
            SET checkpoints_completed = ?, progress_events_json = ?, updated_at = ?
            WHERE mission_id = ? AND status != 'cancelled'
            """,
            (cp, json.dumps(events), now, mission_id),
        )
        conn.execute(
            """
            UPDATE workflow_attempts
            SET lease_expires_at = ?, updated_at = ?
            WHERE run_id = ? AND status IN ('reserved', 'running')
            """,
            (expires_at, now, row["run_id"]),
        )
        return True


def consume_validated_unit(
    mission_id: str,
    *,
    unit_id: str,
    run_id: str,
    units: int = 1,
    lease_owner: Optional[str] = None,
    db_path: Optional[str] = None,
) -> bool:
    """Idempotently consume budget for a single validated scientific unit (e.g., tile_id)."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM workflow_missions WHERE mission_id = ?", (mission_id,)).fetchone()
        if row is None or row["status"] == "cancelled" or row["run_id"] != run_id:
            return False
        attempt = conn.execute("SELECT * FROM workflow_attempts WHERE run_id = ?", (run_id,)).fetchone()
        if attempt is None or attempt["status"] not in ("reserved", "running"):
            return False
        if lease_owner is not None and attempt["lease_owner"] != lease_owner:
            return False

        existing = conn.execute(
            "SELECT 1 FROM workflow_unit_consumptions WHERE mission_id = ? AND unit_id = ?",
            (mission_id, unit_id),
        ).fetchone()
        if existing is not None:
            return False

        charge = max(0, min(int(attempt["reserved_units"]), int(units)))
        now = _utc_now_iso()
        conn.execute(
            """
            INSERT INTO workflow_unit_consumptions (mission_id, unit_id, run_id, user_id, project_id, units, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (mission_id, unit_id, run_id, row["user_id"], row["project_id"], charge, now),
        )
        if charge > 0:
            conn.execute(
                """
                UPDATE workflow_attempts
                SET reserved_units = MAX(0, reserved_units - ?),
                    consumed_units = consumed_units + ?,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (charge, charge, now, run_id),
            )
            conn.execute(
                """
                UPDATE workflow_user_budgets
                SET consumed_units = consumed_units + ?, updated_at = ?
                WHERE user_id = ?
                """,
                (charge, now, row["user_id"]),
            )
            _sync_user_reserved_units(conn, row["user_id"], now)
            conn.execute(
                """
                UPDATE workflow_missions
                SET reserved_units = MAX(0, reserved_units - ?),
                    consumed_units = consumed_units + ?,
                    updated_at = ?
                WHERE mission_id = ?
                """,
                (charge, charge, now, mission_id),
            )
            conn.execute(
                """
                INSERT INTO workflow_ledger (mission_id, run_id, user_id, project_id, action, units, created_at)
                VALUES (?, ?, ?, ?, 'consume_unit', ?, ?)
                """,
                (mission_id, run_id, row["user_id"], row["project_id"], charge, now),
            )
        return True


def finalize_mission(
    *,
    mission_id: str,
    consumed_units: int,
    result_payload: Dict[str, Any],
    run_id: Optional[str] = None,
    lease_owner: Optional[str] = None,
    checkpoints_completed: Optional[int] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically finalize an active attempt and settle budget. Forbids stale run_id, lost lease, and cancelled missions."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM workflow_missions WHERE mission_id = ?", (mission_id,)).fetchone()
        if row is None:
            raise MissionNotFoundError("Mission introuvable.")
        if row["status"] == "cancelled":
            raise MissionCancelledError("Finalisation refusée : la mission a été annulée.")
        active_run_id = run_id or row["run_id"]
        if row["run_id"] != active_run_id:
            raise StaleRunError("Finalisation refusée : tentative obsolète remplacée par une reprise.")
        if row["status"] == "completed":
            return _row_to_dict(row)

        attempt = conn.execute(
            "SELECT * FROM workflow_attempts WHERE run_id = ?",
            (active_run_id,),
        ).fetchone()
        if attempt is None or attempt["status"] not in ("reserved", "running"):
            raise StaleRunError("Finalisation refusée : réservation inactive ou déjà clôturée.")
        if lease_owner is not None and attempt["lease_owner"] != lease_owner:
            raise StaleRunError("Finalisation refusée : bail perdu au profit d’une autre tentative.")

        remaining_reserved = int(attempt["reserved_units"])
        already_consumed_in_attempt = int(attempt["consumed_units"])
        if already_consumed_in_attempt > 0:
            actual_consumed = 0
            refunded = remaining_reserved
            total_attempt_consumed = already_consumed_in_attempt
        else:
            actual_consumed = max(0, min(remaining_reserved, int(consumed_units)))
            refunded = max(0, remaining_reserved - actual_consumed)
            total_attempt_consumed = actual_consumed
        now = _utc_now_iso()

        events = json.loads(row["progress_events_json"] or "[]")
        events.append({"step": "completed", "label": "Traitement terminé", "at": now})

        conn.execute(
            """
            UPDATE workflow_attempts
            SET status = 'completed', reserved_units = 0, consumed_units = ?, refunded_units = ?, updated_at = ?
            WHERE run_id = ? AND status IN ('reserved', 'running')
            """,
            (total_attempt_consumed, refunded, now, active_run_id),
        )
        if actual_consumed > 0:
            conn.execute(
                """
                UPDATE workflow_user_budgets
                SET consumed_units = consumed_units + ?, updated_at = ?
                WHERE user_id = ?
                """,
                (actual_consumed, now, row["user_id"]),
            )
        _sync_user_reserved_units(conn, row["user_id"], now)

        updated_budget = conn.execute(
            "SELECT * FROM workflow_user_budgets WHERE user_id = ?",
            (row["user_id"],),
        ).fetchone()
        budget_snapshot = {
            "estimated_units": int(row["estimated_units"]),
            "reserved_units": remaining_reserved + already_consumed_in_attempt,
            "consumed_units": total_attempt_consumed,
            "refunded_units": refunded,
            "remaining_units": max(
                0,
                int(updated_budget["authorized_units"]) - int(updated_budget["reserved_units"]) - int(updated_budget["consumed_units"]),
            ),
        }

        final_payload = dict(result_payload)
        final_payload["budget"] = budget_snapshot
        final_payload["progress_events"] = events
        cp = int(checkpoints_completed) if checkpoints_completed is not None else int(row["checkpoints_completed"])

        conn.execute(
            """
            UPDATE workflow_missions
            SET status = 'completed',
                reserved_units = 0,
                consumed_units = consumed_units + ?,
                refunded_units = refunded_units + ?,
                checkpoints_completed = ?,
                progress_events_json = ?,
                result_json = ?,
                updated_at = ?
            WHERE mission_id = ? AND status NOT IN ('cancelled', 'completed')
            """,
            (actual_consumed, refunded, cp, json.dumps(events), json.dumps(final_payload), now, mission_id),
        )
        if actual_consumed > 0:
            conn.execute(
                """
                INSERT INTO workflow_ledger (mission_id, run_id, user_id, project_id, action, units, created_at)
                VALUES (?, ?, ?, ?, 'finalize', ?, ?)
                """,
                (mission_id, active_run_id, row["user_id"], row["project_id"], actual_consumed, now),
            )
        if refunded > 0:
            conn.execute(
                """
                INSERT INTO workflow_ledger (mission_id, run_id, user_id, project_id, action, units, created_at)
                VALUES (?, ?, ?, ?, 'refund', ?, ?)
                """,
                (mission_id, active_run_id, row["user_id"], row["project_id"], refunded, now),
            )
        updated = conn.execute("SELECT * FROM workflow_missions WHERE mission_id = ?", (mission_id,)).fetchone()
        return _row_to_dict(updated)


def fail_mission(
    mission_id: str,
    error_detail: str,
    consumed_units: int = 0,
    *,
    run_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> None:
    """Idempotently release the active attempt's reserved units on failure without affecting other missions."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM workflow_missions WHERE mission_id = ?", (mission_id,)).fetchone()
        if row is None or row["status"] in ("cancelled", "completed"):
            return
        active_run_id = run_id or row["run_id"]
        if row["run_id"] != active_run_id:
            return
        attempt = conn.execute(
            "SELECT * FROM workflow_attempts WHERE run_id = ?",
            (active_run_id,),
        ).fetchone()
        if attempt is None or attempt["status"] not in ("reserved", "running"):
            return

        reserved = int(attempt["reserved_units"])
        actual_consumed = max(0, min(reserved, int(consumed_units)))
        refunded = max(0, reserved - actual_consumed)
        now = _utc_now_iso()
        events = json.loads(row["progress_events_json"] or "[]")
        events.append({"step": "failed", "label": error_detail[:200], "at": now})

        conn.execute(
            """
            UPDATE workflow_attempts
            SET status = 'failed', consumed_units = ?, refunded_units = ?, updated_at = ?
            WHERE run_id = ? AND status IN ('reserved', 'running')
            """,
            (actual_consumed, refunded, now, active_run_id),
        )
        conn.execute(
            """
            UPDATE workflow_user_budgets
            SET consumed_units = consumed_units + ?, updated_at = ?
            WHERE user_id = ?
            """,
            (actual_consumed, now, row["user_id"]),
        )
        _sync_user_reserved_units(conn, row["user_id"], now)
        conn.execute(
            """
            UPDATE workflow_missions
            SET status = 'failed', reserved_units = 0,
                consumed_units = consumed_units + ?,
                refunded_units = refunded_units + ?,
                progress_events_json = ?, error_detail = ?, updated_at = ?
            WHERE mission_id = ? AND status NOT IN ('cancelled', 'completed')
            """,
            (actual_consumed, refunded, json.dumps(events), error_detail[:500], now, mission_id),
        )
        if refunded > 0:
            conn.execute(
                """
                INSERT INTO workflow_ledger (mission_id, run_id, user_id, project_id, action, units, created_at)
                VALUES (?, ?, ?, ?, 'refund', ?, ?)
                """,
                (mission_id, active_run_id, row["user_id"], row["project_id"], refunded, now),
            )


def cancel_workflow_mission(
    user_id: str,
    mission_id: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Persistently & idempotently cancel a mission, releasing only any still-active attempt reservation."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM workflow_missions WHERE mission_id = ? AND user_id = ?",
            (mission_id, user_id),
        ).fetchone()
        if row is None:
            raise MissionNotFoundError("Mission introuvable ou non autorisée.")
        if row["status"] == "completed":
            raise IdempotencyConflictError("Mission déjà terminée : annulation impossible.")
        if row["status"] == "cancelled":
            return _row_to_dict(row)

        now = _utc_now_iso()
        active_attempts = conn.execute(
            """
            SELECT * FROM workflow_attempts
            WHERE mission_id = ? AND status IN ('reserved', 'running')
            """,
            (mission_id,),
        ).fetchall()

        newly_refunded = 0
        for att in active_attempts:
            att_refund = max(0, int(att["reserved_units"]))
            newly_refunded += att_refund
            conn.execute(
                """
                UPDATE workflow_attempts
                SET status = 'cancelled', refunded_units = ?, updated_at = ?
                WHERE run_id = ? AND status IN ('reserved', 'running')
                """,
                (att_refund, now, att["run_id"]),
            )
            if att_refund > 0:
                conn.execute(
                    """
                    INSERT INTO workflow_ledger (mission_id, run_id, user_id, project_id, action, units, created_at)
                    VALUES (?, ?, ?, ?, 'cancel_refund', ?, ?)
                    """,
                    (mission_id, att["run_id"], user_id, row["project_id"], att_refund, now),
                )

        _sync_user_reserved_units(conn, user_id, now)

        events = json.loads(row["progress_events_json"] or "[]")
        events.append({"step": "cancelled", "label": "Mission annulée par l’utilisateur", "at": now})

        conn.execute(
            """
            UPDATE workflow_missions
            SET status = 'cancelled', reserved_units = 0,
                refunded_units = refunded_units + ?,
                progress_events_json = ?, updated_at = ?
            WHERE mission_id = ?
            """,
            (newly_refunded, json.dumps(events), now, mission_id),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO mission_cancellations (owner_scope, project_scope, mission_id, cancelled_at)
            VALUES (?, ?, ?, ?)
            """,
            (f"user:{user_id}", row["project_id"], mission_id, now),
        )
        updated = conn.execute("SELECT * FROM workflow_missions WHERE mission_id = ?", (mission_id,)).fetchone()
        return _row_to_dict(updated)


def get_workflow_mission(user_id: str, mission_id: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM workflow_missions WHERE mission_id = ? AND user_id = ?",
            (mission_id, user_id),
        ).fetchone()
        if row is None:
            raise MissionNotFoundError("Mission introuvable ou non autorisée.")
        return _row_to_dict(row)


def prepare_mission_resume(
    user_id: str,
    mission_id: str,
    default_budget: int,
    db_path: Optional[str] = None,
    *,
    expected_fingerprint: Optional[str] = None,
    expected_project_id: Optional[str] = None,
    lease_seconds: Optional[int] = None,
    lease_owner: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Explicitly resume a failed/abandoned mission with strict input-fingerprint & lease-expiry checks."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM workflow_missions WHERE mission_id = ? AND user_id = ?",
            (mission_id, user_id),
        ).fetchone()
        if row is None:
            raise MissionNotFoundError("Mission introuvable ou non autorisée.")
        if expected_project_id is not None and row["project_id"] != expected_project_id:
            raise IdempotencyConflictError("Reprise refusée : le projet de la mission ne correspond pas.")
        if expected_fingerprint is not None and row["input_fingerprint"] != expected_fingerprint:
            raise IdempotencyConflictError(
                "Reprise incompatible : les données ou paramètres scientifiques ont changé."
            )
        if row["status"] == "cancelled":
            raise MissionCancelledError("Reprise refusée : cette mission a été annulée.")
        if row["status"] == "completed":
            return "replay", _row_to_dict(row)

        now = _utc_now_iso()
        if row["status"] in ("reserved", "running"):
            active_att = conn.execute(
                "SELECT * FROM workflow_attempts WHERE run_id = ?",
                (row["run_id"],),
            ).fetchone()
            if not _is_lease_expired(active_att, now):
                return "in_flight", _row_to_dict(row)
            # Lease expired: atomically close abandoned attempt & release its reservation before re-reserving
            _close_expired_attempts(conn, mission_id, user_id, row["project_id"], now)

        consumed_row = conn.execute(
            "SELECT COALESCE(SUM(units), 0) AS total_units FROM workflow_unit_consumptions WHERE mission_id = ?",
            (mission_id,),
        ).fetchone()
        already_consumed = int(consumed_row["total_units"]) if consumed_row else 0
        remaining_units = max(0, int(row["estimated_units"]) - already_consumed)
        budget_row = _ensure_user_budget(conn, user_id, default_budget)
        available = (
            int(budget_row["authorized_units"])
            - int(budget_row["reserved_units"])
            - int(budget_row["consumed_units"])
        )
        if remaining_units > available:
            raise InsufficientBudgetError(
                f"Budget insuffisant pour la reprise : {remaining_units} unité(s) requise(s), {available} disponible(s)."
            )

        new_run_id = str(uuid.uuid4())
        owner = lease_owner or _make_lease_owner()
        expires_at = _lease_expiry_iso(lease_seconds)
        events = json.loads(row["progress_events_json"] or "[]")
        events.append({"step": "resumed", "label": f"Reprise (unités déjà validées : {already_consumed})", "at": now})

        conn.execute(
            """
            INSERT INTO workflow_attempts (
                run_id, mission_id, user_id, project_id, status, reserved_units,
                consumed_units, refunded_units, lease_owner, lease_expires_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'reserved', ?, 0, 0, ?, ?, ?, ?)
            """,
            (new_run_id, mission_id, user_id, row["project_id"], remaining_units, owner, expires_at, now, now),
        )
        _sync_user_reserved_units(conn, user_id, now)
        conn.execute(
            """
            UPDATE workflow_missions
            SET run_id = ?, status = 'reserved', reserved_units = ?, error_detail = NULL,
                progress_events_json = ?, updated_at = ?
            WHERE mission_id = ?
            """,
            (new_run_id, remaining_units, json.dumps(events), now, mission_id),
        )
        if remaining_units > 0:
            conn.execute(
                """
                INSERT INTO workflow_ledger (mission_id, run_id, user_id, project_id, action, units, created_at)
                VALUES (?, ?, ?, ?, 'reserve', ?, ?)
                """,
                (mission_id, new_run_id, user_id, row["project_id"], remaining_units, now),
            )
        updated = conn.execute("SELECT * FROM workflow_missions WHERE mission_id = ?", (mission_id,)).fetchone()
        out = _row_to_dict(updated)
        out["lease_owner"] = owner
        return "execute", out


def persist_cancellation(owner_scope: str, project_scope: str, mission_id: str, db_path: Optional[str] = None) -> None:
    """Persist cancellation across processes for both agent and workflow missions."""
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        now = _utc_now_iso()
        conn.execute(
            """
            INSERT OR REPLACE INTO mission_cancellations (owner_scope, project_scope, mission_id, cancelled_at)
            VALUES (?, ?, ?, ?)
            """,
            (owner_scope, project_scope, mission_id, now),
        )
        row = conn.execute("SELECT * FROM workflow_missions WHERE mission_id = ?", (mission_id,)).fetchone()
        if row is not None and row["status"] not in ("completed", "cancelled"):
            conn.execute(
                """
                UPDATE workflow_attempts
                SET status = 'cancelled', refunded_units = reserved_units, updated_at = ?
                WHERE mission_id = ? AND status IN ('reserved', 'running')
                """,
                (now, mission_id),
            )
            _sync_user_reserved_units(conn, row["user_id"], now)
            conn.execute(
                """
                UPDATE workflow_missions
                SET status = 'cancelled', reserved_units = 0, updated_at = ?
                WHERE mission_id = ? AND status NOT IN ('completed', 'cancelled')
                """,
                (now, mission_id),
            )


def is_mission_cancelled(owner_scope: str, project_scope: str, mission_id: str, db_path: Optional[str] = None) -> bool:
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT 1 FROM mission_cancellations
            WHERE owner_scope = ? AND project_scope = ? AND mission_id = ?
            """,
            (owner_scope, project_scope, mission_id),
        ).fetchone()
        if row is not None:
            return True
        wf_row = conn.execute(
            "SELECT status FROM workflow_missions WHERE mission_id = ?",
            (mission_id,),
        ).fetchone()
        return bool(wf_row is not None and wf_row["status"] == "cancelled")
