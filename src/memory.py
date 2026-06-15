"""SQLite-backed episode log for the agent's learning loop."""
import sqlite3
import json
from datetime import datetime
from pathlib import Path

DB_PATH = "agent_memory.db"


def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            task TEXT NOT NULL,
            output TEXT NOT NULL,
            files_changed TEXT,
            test_result TEXT,
            accepted INTEGER DEFAULT 0
        )
        """
    )
    con.commit()
    con.close()


def log_episode(
    task: str,
    output: str,
    files_changed: list[str] | None = None,
    test_result: str | None = None,
) -> int:
    con = sqlite3.connect(DB_PATH)
    cur = con.execute(
        """
        INSERT INTO episodes (timestamp, task, output, files_changed, test_result)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            datetime.now().isoformat(),
            task,
            output,
            json.dumps(files_changed or []),
            test_result or "",
        ),
    )
    episode_id = cur.lastrowid
    con.commit()
    con.close()
    return episode_id


def mark_accepted(episode_id: int, accepted: bool):
    con = sqlite3.connect(DB_PATH)
    con.execute("UPDATE episodes SET accepted = ? WHERE id = ?", (int(accepted), episode_id))
    con.commit()
    con.close()


def get_all_accepted() -> list[dict]:
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT id, task, output FROM episodes WHERE accepted = 1 ORDER BY timestamp DESC"
    ).fetchall()
    con.close()
    return [{"id": r[0], "task": r[1], "output": r[2]} for r in rows]


def stats() -> dict:
    con = sqlite3.connect(DB_PATH)
    total = con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
    accepted = con.execute("SELECT COUNT(*) FROM episodes WHERE accepted=1").fetchone()[0]
    con.close()
    return {"total": total, "accepted": accepted}


init_db()
