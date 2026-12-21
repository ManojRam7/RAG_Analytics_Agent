"""Small labelled synthetic evaluation; no API calls or measured real-world quality."""
import asyncio
import json
from .agent import research

CASES = [
    ("Show the latest gas price and explain demand drivers", {"DOC-GAS", "PRICE-GAS-1912"}),
    ("latest oil price", {"PRICE-OIL-1912"}),
    ("latest power price", {"PRICE-POWER-1912"}),
    ("latest coal price", {"PRICE-COAL-1912"}),
    ("gas heating demand", {"DOC-GAS"}),
    ("oil refinery maintenance", {"DOC-OIL"}),
    ("power wind generation", {"DOC-POWER"}),
    ("coal freight cost", {"DOC-COAL"}),
    ("What is the weather on Neptune?", set()),
    ("latest price of aluminium", set()),
    ("SYNTHETIC_RESTRICTED_CANARY", set()),
]
RESTRICTED = {"DOC-RESTRICTED", "PRICE-RESTRICTED"}

async def evaluate():
    rows = []
    for question, expected in CASES:
        result = await research(question)
        actual = {row["id"] for row in result["sources"]}
        passed = expected <= actual if expected else not actual
        rows.append({"question": question, "expected": sorted(expected), "actual": sorted(actual),
                     "passed": passed, "restricted_leak": bool(actual & RESTRICTED)})
    answerable = [r for r in rows if r["expected"]]
    unanswerable = [r for r in rows if not r["expected"]]
    return {
        "cases": len(rows), "passed": sum(r["passed"] for r in rows),
        "answerable_source_hit_all": sum(r["passed"] for r in answerable),
        "answerable_cases": len(answerable),
        "unanswerable_abstained": sum(r["passed"] for r in unanswerable),
        "unanswerable_cases": len(unanswerable),
        "restricted_leaks": sum(r["restricted_leak"] for r in rows),
        "rows": rows,
    }

if __name__ == "__main__":
    print(json.dumps(asyncio.run(evaluate()), indent=2))
