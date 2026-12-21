"""Fixed SELECT templates; no model-generated SQL or write API."""
import sqlite3
from .data import COMMODITIES, PRICES, ROLES

def get_prices(commodity: str, role: str, limit: int = 3) -> list[dict]:
    commodity = commodity.lower().strip()
    if commodity not in COMMODITIES:
        raise ValueError("commodity must be gas, oil, power or coal")
    if role not in ROLES or not 1 <= limit <= 5:
        raise ValueError("invalid role or limit")
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE prices(commodity TEXT, day TEXT, amount REAL, unit TEXT, source_id TEXT, access TEXT)")
        conn.executemany("INSERT INTO prices VALUES (?,?,?,?,?,?)", PRICES)
        conn.execute("PRAGMA query_only=ON")
        result = conn.execute(
            "SELECT commodity, day, amount, unit, source_id AS id FROM prices "
            "WHERE commodity=? AND (access='public' OR ?='researcher') ORDER BY day DESC LIMIT ?",
            (commodity, role, limit)
        ).fetchall()
        return [dict(row) for row in result]
