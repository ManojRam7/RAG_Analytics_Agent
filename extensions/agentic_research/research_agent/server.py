"""Real MCP stdio server exposing bounded, read-only research tools."""
import json
import os
from mcp.server.fastmcp import FastMCP
from .data import ROLES
from .retrieval import search
from .warehouse import get_prices

role = os.environ.get("AUM_RESEARCH_ROLE", "analyst")
if role not in ROLES:
    raise ValueError("invalid server-side role configuration")
# Optional model must already exist locally. Only synthetically generated fixtures are indexed.
model = None
model_path = os.environ.get("AUM_LOCAL_EMBEDDING_MODEL")
if model_path:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_path, local_files_only=True)
mcp = FastMCP("Synthetic Commodity Research")

@mcp.tool()
def search_reports(query: str, k: int = 3) -> str:
    """Search permitted fictional documents with BM25 and FAISS; returns source IDs."""
    return json.dumps(search(query, role, k, model=model))

@mcp.tool()
def commodity_prices(commodity: str, limit: int = 3) -> str:
    """Retrieve fictional commodity prices from an allowlisted read-only query."""
    return json.dumps(get_prices(commodity, role, limit))

if __name__ == "__main__":
    mcp.run(transport="stdio")
