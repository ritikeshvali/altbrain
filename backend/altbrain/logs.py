"""Read-only log store over data/logs.jsonl (synthetic, see scripts/make_logs.py)."""
import json
import sqlite3
import threading
from pathlib import Path

LOGS = Path(__file__).resolve().parent.parent / "data" / "logs.jsonl"
MAX_ROWS = 50


class LogStore:
    def __init__(self, path: Path = LOGS):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE logs (id TEXT PRIMARY KEY, ts TEXT, service TEXT, level TEXT, message TEXT)")
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        self.db.executemany("INSERT INTO logs VALUES (:id, :ts, :service, :level, :message)", rows)
        self.db.execute("CREATE INDEX by_service ON logs (service, ts)")

    def services(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT service, COUNT(*), SUM(level = 'ERROR'), MIN(ts), MAX(ts) "
                                   "FROM logs GROUP BY service ORDER BY service").fetchall()
        return [dict(zip(("service", "lines", "errors", "first", "last"), r)) for r in rows]

    def query(self, service: str, level: str | None = None, contains: str | None = None,
              since: str | None = None, until: str | None = None, limit: int = 20) -> list[dict]:
        sql, args = "SELECT id, ts, level, message FROM logs WHERE service = ?", [service]
        if level:
            sql, args = sql + " AND level = ?", args + [level.upper()]
        if contains:
            sql, args = sql + " AND instr(lower(message), lower(?)) > 0", args + [contains]
        if since:
            sql, args = sql + " AND ts >= ?", args + [since]
        if until:
            sql, args = sql + " AND ts <= ?", args + [until]
        limit = max(1, min(int(limit), MAX_ROWS))
        with self.lock:
            rows = self.db.execute(sql + " ORDER BY ts, id LIMIT ?", args + [limit]).fetchall()
        return [dict(zip(("id", "ts", "level", "message"), r)) for r in rows]
