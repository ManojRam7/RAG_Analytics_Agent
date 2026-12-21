"""StateGraph planning, MCP tool routing and citation-preserving answer generation."""
import asyncio
import json
import os
import re
import sys
from typing import TypedDict, Literal, Callable
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
from .data import COMMODITIES, ROLES

class Plan(BaseModel):
    route: Literal["documents", "warehouse", "both", "abstain"]
    commodity: Literal["gas", "oil", "power", "coal"] | None = None

class State(TypedDict, total=False):
    question: str
    route: str
    commodity: str | None
    sources: list[dict]
    answer: str
    trace: list[str]
    error: str

def deterministic_plan(question: str) -> Plan:
    words = set(re.findall(r"[a-z]+", question.lower()))
    aliases = {"electricity": "power", "crude": "oil"}
    commodity = next((c for c in ("gas","oil","power","coal") if c in words or any(w in words and a == c for w,a in aliases.items())), None)
    wants_numbers = bool(words & {"price","prices","quote","quotes","latest","value","values","assessment"})
    wants_explanation = bool(words & {"why","drivers","driver","explain","cause","causes","affect","affects","demand","supply"})
    if wants_numbers and not commodity:
        return Plan(route="documents" if wants_explanation else "abstain")
    if wants_numbers and commodity:
        return Plan(route="both" if wants_explanation else "warehouse", commodity=commodity)
    return Plan(route="documents", commodity=commodity)

async def call_tool(session: ClientSession, name: str, args: dict) -> list[dict]:
    if name not in {"search_reports", "commodity_prices"}:
        raise ValueError("tool not allowlisted")
    result = await session.call_tool(name, args)
    if result.isError:
        raise RuntimeError(f"{name} returned an error")
    for item in result.content:
        if item.type == "text":
            rows = json.loads(item.text)
            if not isinstance(rows, list) or not all(isinstance(r, dict) and "id" in r for r in rows):
                raise RuntimeError("invalid tool output")
            return rows
    raise RuntimeError("missing tool output")

def build_graph(session: ClientSession, planner: Callable[[str], Plan] | None = None):
    def plan(state: State):
        q = state["question"].strip()
        if not q or len(q) > 500:
            raise ValueError("question must be 1–500 characters")
        baseline = deterministic_plan(q)
        chosen = baseline
        if planner is not None:
            try:
                proposed = Plan.model_validate(planner(q))
                # Model may refine intent only; cannot select a new commodity or arbitrary tools.
                if proposed.commodity in (None, baseline.commodity) and (
                    proposed.route not in ("warehouse", "both") or proposed.commodity in COMMODITIES
                ):
                    chosen = proposed
            except Exception:
                chosen = baseline  # safe deterministic fallback
        return {"route": chosen.route, "commodity": chosen.commodity, "sources": [], "trace": ["plan:" + chosen.route]}

    async def docs(state: State):
        rows = await call_tool(session, "search_reports", {"query": state["question"], "k": 2})
        return {"sources": state["sources"] + rows, "trace": state["trace"] + ["mcp:search_reports"]}

    async def prices(state: State):
        rows = await call_tool(session, "commodity_prices", {"commodity": state["commodity"], "limit": 2})
        return {"sources": state["sources"] + rows, "trace": state["trace"] + ["mcp:commodity_prices"]}

    def render(state: State):
        if not state["sources"]:
            return {"answer": "No relevant evidence found in the permitted synthetic dataset.", "trace": state["trace"] + ["abstain"]}
        lines = ["Synthetic demonstration evidence (not actual commodity prices):"]
        for row in state["sources"]:
            if "text" in row:
                lines.append(f'[{row["id"]}] {row["title"]}: {row["text"]}')
            else:
                lines.append(f'[{row["id"]}] {row["day"]} {row["commodity"]}: {row["amount"]} {row["unit"]}.')
        return {"answer": "\n".join(lines), "trace": state["trace"] + ["render"]}

    graph = StateGraph(State)
    for name, node in [("plan", plan), ("documents", docs), ("warehouse", prices), ("render", render)]:
        graph.add_node(name, node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", lambda s: s["route"], {"documents": "documents", "warehouse": "warehouse", "both": "documents", "abstain": "render"})
    graph.add_conditional_edges("documents", lambda s: "warehouse" if s["route"] == "both" else "render", {"warehouse": "warehouse", "render": "render"})
    graph.add_edge("warehouse", "render")
    graph.add_edge("render", END)
    return graph.compile()

async def research(question: str, role: str = "analyst", planner=None) -> State:
    if role not in ROLES:
        raise ValueError("invalid local demonstration role")
    env = {"AUM_RESEARCH_ROLE": role}
    if os.environ.get("AUM_LOCAL_EMBEDDING_MODEL"):
        env["AUM_LOCAL_EMBEDDING_MODEL"] = os.environ["AUM_LOCAL_EMBEDDING_MODEL"]
    params = StdioServerParameters(command=sys.executable, args=["-m", "research_agent.server"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = {tool.name for tool in (await session.list_tools()).tools}
            if not {"search_reports", "commodity_prices"} <= names:
                raise RuntimeError("required MCP tools unavailable")
            graph = build_graph(session, planner)
            return await graph.ainvoke({"question": question})

def run(question: str, role: str = "analyst", planner=None):
    return asyncio.run(research(question, role, planner))
