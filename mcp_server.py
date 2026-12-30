"""Future-scope item: export the saved tool library as an MCP server so other AI apps can use it.

    pip install mcp
    python mcp_server.py            # stdio transport, e.g. for Claude Desktop / Claude Code

Every call still runs inside the ToolSmith sandbox.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # pragma: no cover
    sys.exit("Install the MCP SDK first: pip install mcp")

from agent.nodes.executor import run_plan  # noqa: E402
from library.store import get_library  # noqa: E402

mcp = FastMCP("toolsmith")


@mcp.tool()
def list_toolsmith_tools(query: str = "") -> str:
    """List tools in the ToolSmith library (optionally only those matching a natural-language query)."""
    lib = get_library()
    tools = lib.search(query, k=10, max_distance=0.9) if query else lib.list_tools()
    return json.dumps([{"name": t["name"], "signature": t["signature"], "description": t["description"],
                        "uses": t["usage_count"]} for t in tools], indent=2)


@mcp.tool()
def run_toolsmith_tool(name: str, arguments: dict) -> str:
    """Run one saved ToolSmith tool in the sandbox with keyword arguments; returns its output preview."""
    if not get_library().has_active(name):
        return f"No active tool named {name!r}. Call list_toolsmith_tools first."
    with tempfile.TemporaryDirectory() as out:
        records, outputs, _ = run_plan([{"id": 1, "tool": name, "inputs": arguments}], {}, {}, Path(out))
        r = records[0]
        get_library().record_usage(name, r["ok"], run_id="mcp", error=r.get("error", ""))
        return r.get("output", "") if r["ok"] else f"Error: {r.get('error')}"


if __name__ == "__main__":
    mcp.run()
