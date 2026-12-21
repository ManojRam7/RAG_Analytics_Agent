import asyncio
import json
import sys
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from research_agent.agent import Plan, deterministic_plan, run
from research_agent.retrieval import search
from research_agent.warehouse import get_prices

def test_document_retrieval_and_warehouse_scope():
    assert search("gas heating demand", "analyst")[0]["id"] == "DOC-GAS"
    assert all(row["id"] != "DOC-RESTRICTED" for row in search("SYNTHETIC_RESTRICTED_CANARY", "analyst"))
    assert search("SYNTHETIC_RESTRICTED_CANARY", "researcher")[0]["id"] == "DOC-RESTRICTED"
    assert all(row["id"] != "PRICE-RESTRICTED" for row in get_prices("gas", "analyst"))
    assert get_prices("gas", "researcher")[0]["id"] == "PRICE-RESTRICTED"

def test_query_validation():
    with pytest.raises(ValueError):
        get_prices("gas'; DROP TABLE prices; --", "analyst")
    with pytest.raises(ValueError):
        get_prices("gas", "admin")
    with pytest.raises(ValueError):
        get_prices("gas", "analyst", 100)
    with pytest.raises(ValueError):
        search("gas", "analyst", 99)

def test_graph_tools_and_citations():
    result = run("Show the latest gas price and explain demand drivers")
    assert result["trace"] == ["plan:both", "mcp:search_reports", "mcp:commodity_prices", "render"]
    assert "[PRICE-GAS-1912]" in result["answer"]
    assert "[DOC-GAS]" in result["answer"]
    assert "PRICE-RESTRICTED" not in result["answer"]
    assert "DOC-RESTRICTED" not in result["answer"]
    assert "Synthetic demonstration" in result["answer"]

def test_warehouse_only():
    result = run("latest oil price")
    assert result["trace"] == ["plan:warehouse", "mcp:commodity_prices", "render"]
    assert result["sources"][0]["id"] == "PRICE-OIL-1912"

def test_unanswerable_and_invalid_tool_routing():
    result = run("What is the weather on Neptune?")
    assert result["trace"][-1] == "abstain"
    assert not result["sources"]
    result = run("latest price of aluminium")
    assert result["trace"] == ["plan:abstain", "abstain"]
    assert deterministic_plan("price").route == "abstain"

def test_model_planner_interface_and_fallback():
    result = run("gas supply", planner=lambda _: Plan(route="both", commodity="gas"))
    assert "mcp:commodity_prices" in result["trace"]
    result = run("gas supply", planner=lambda _: {"route":"warehouse", "commodity":"oil"})
    assert result["trace"][0] == "plan:documents"
    result = run("gas supply", planner=lambda _: {"route":"execute_sql", "commodity":"gas"})
    assert result["trace"][0] == "plan:documents"

def test_actual_mcp_protocol_tool_list_and_refusal():
    async def exercise():
        params = StdioServerParameters(command=sys.executable, args=["-m","research_agent.server"], env={"AUM_RESEARCH_ROLE":"analyst"})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {t.name for t in tools.tools} == {"search_reports", "commodity_prices"}
                result = await session.call_tool("commodity_prices", {"commodity":"gas'; DROP TABLE prices;--"})
                assert result.isError
                result = await session.call_tool("commodity_prices", {"commodity":"gas","limit":1})
                assert not result.isError
                rows = json.loads(result.content[0].text)
                assert rows[0]["id"] == "PRICE-GAS-1912"
    asyncio.run(exercise())
