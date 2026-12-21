"""Synthetic fixtures only. No Argus data and no real price assessments."""
REPORTS = [
    {"id": "DOC-GAS", "access": "public", "title": "Gas market driver note",
     "text": "Synthetic gas market: colder weather raises heating demand. Storage withdrawals and pipeline constraints can tighten supply."},
    {"id": "DOC-OIL", "access": "public", "title": "Crude oil driver note",
     "text": "Synthetic crude oil market: refinery maintenance reduces near-term crude demand. Inventory changes and shipping disruptions affect supply."},
    {"id": "DOC-POWER", "access": "public", "title": "Power market driver note",
     "text": "Synthetic power market: wind generation reduces marginal electricity demand on thermal plants. Grid congestion affects regional pricing."},
    {"id": "DOC-COAL", "access": "public", "title": "Coal market driver note",
     "text": "Synthetic coal market: freight cost, inventories and industrial demand influence physical trade."},
    {"id": "DOC-RESTRICTED", "access": "researcher", "title": "Restricted fictional scenario",
     "text": "SYNTHETIC_RESTRICTED_CANARY: confidential demonstration scenario for gas supply assumptions; access is researcher only."},
]
# All amounts, dates, units and source IDs are generated illustrative values.
PRICES = [
    ("gas", "2026-12-18", 41.2, "fictional GBP/MWh", "PRICE-GAS-1812", "public"),
    ("gas", "2026-12-19", 42.5, "fictional GBP/MWh", "PRICE-GAS-1912", "public"),
    ("oil", "2026-12-18", 68.1, "fictional USD/bbl", "PRICE-OIL-1812", "public"),
    ("oil", "2026-12-19", 69.0, "fictional USD/bbl", "PRICE-OIL-1912", "public"),
    ("power", "2026-12-19", 82.4, "fictional GBP/MWh", "PRICE-POWER-1912", "public"),
    ("coal", "2026-12-19", 91.0, "fictional USD/t", "PRICE-COAL-1912", "public"),
    ("gas", "2026-12-20", 999.0, "fictional GBP/MWh", "PRICE-RESTRICTED", "researcher"),
]
COMMODITIES = frozenset({"gas", "oil", "power", "coal"})
ROLES = frozenset({"analyst", "researcher"})

def visible(access: str, role: str) -> bool:
    if role not in ROLES:
        raise ValueError("unsupported role")
    return access == "public" or role == "researcher"
