# Agentic commodity research extension — LangGraph + MCP

An independent, AI-assisted educational portfolio extension to the RAG Analytics Agent. It uses **fictional** commodity reports and price records, never Argus Media data, client data or actual price assessments. The original RAG app is unchanged.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> P[LangGraph typed planning]
    P -->|documents or both| D[MCP search_reports]
    P -->|warehouse| W[MCP commodity_prices]
    D -->|both| W
    D -->|documents| A[Evidence renderer]
    W --> A
    P -->|unsupported| A
    D --> F[BM25 + FAISS + reciprocal rank fusion]
    W --> S[Read-only parameterised SQLite SELECT]
```

- A genuine LangGraph StateGraph routes document, warehouse, combined and abstention paths.
- FastMCP from the official MCP Python SDK exposes two typed tools over stdio. The client performs protocol initialization, tool discovery and calls in a subprocess. The graph invokes those tools, not direct database shortcuts.
- Read-only warehouse retrieval uses fixed SQL templates, bound parameters, an allowlisted commodity and bounded result size. A local simulated role filters rows and documents before indexing; it is not externally supplied as a tool argument.
- Hybrid retrieval combines BM25 and FAISS inner-product vector search with reciprocal rank fusion. The default offline embedding is a deterministic lexical hash, not a pretrained semantic embedding. An optional locally installed sentence-transformer model can be enabled via AUM_LOCAL_EMBEDDING_MODEL after installing sentence-transformers. The optional path is not part of the verified offline benchmark.
- Answers preserve source IDs and extract evidence verbatim; the default router is deterministic. An optional explicit OpenAI planning adapter can classify intent via a Pydantic schema (install langchain-openai and supply your own API key), with validated route/commodity and deterministic fallback. Only use fictional questions with external providers. The live provider path is not tested; the planner interface is covered with a test double.
- No arbitrary SQL, network tools, credentials or corporate data are exposed.

## Run and test

From this directory (Python 3.12):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m research_agent.cli "Show the latest gas price and explain demand drivers"
python -m research_agent.evaluate
```

For standalone MCP usage, run `python -m research_agent.server` over stdio. Set `AUM_RESEARCH_ROLE=analyst` (default) or `researcher` in the local server environment; the latter is an explicitly configured demonstration principal, not authenticated identity. The Dockerfile is provided as a reference; it has not been built in the local verification. Optional semantic backend: install sentence-transformers and set `AUM_LOCAL_EMBEDDING_MODEL` to the path of an already downloaded trusted model directory in the server environment. No implicit download.

Optional live planner (may incur provider charges; not required for testing): install langchain-openai, set your authorized OpenAI API key in your shell (never commit it), then supply `--llm-model <your-authorized-model>`. The planner classifies intent only, not arbitrary SQL or unrestricted tool execution; evidence rendering remains deterministic. The local test suite uses a test double, not a paid API.

## Evidence and limitations

- 7 local pytest tests passed on Python 3.12, LangGraph 1.3.5, MCP SDK 1.30.0 and FAISS 1.16.1. Tests include actual MCP tool initialization/discovery/calls, graph routing, citations, no-source abstention, SQL injection rejection, simulated role restrictions, planner validation and fallback.
- The labelled evaluation contains 11 authored synthetic questions. Observed 11/11 fixture cases passed: 8/8 answerable cases returned all expected source IDs, 3/3 unanswerable/restricted queries abstained, and 0 restricted source IDs were returned. See evaluation.json. It is a fixture regression suite, not a held-out real-world performance benchmark. No claims about enterprise quality or factual market intelligence.
- A first test found an irrelevant match for a question about Neptune; the lexical admission filter was tightened to require more than half of query terms to overlap before ranking. This is an illustrative precision/recall trade-off; longer or paraphrased questions can be missed. The optional semantic backend requires its own thresholds, held-out evaluation and security review.
- No production authentication, enterprise SSO, corporate ACL integration, physical database/warehouse deployment, LLM factual synthesis, GraphRAG, externally tested Docker deployment, or paid-model accuracy evaluation. Local configured roles simulate access control, not enterprise security. The MCP subprocess is not an authenticated internet service.
- Not a commercial project, employer assignment, or live commodity platform. AI-assisted implementation; candidate should study and reproduce it before describing personal ownership in an interview.

## Documentation

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Official MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
