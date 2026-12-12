"""Layer 2 real check: Cognito login and refresh, a refused token, and the deployed server's tool list.

Free: no search runs unless --search is given. Never prints a token.
Run from the repo root:  .venv/Scripts/python.exe scripts/smoke_mcp.py

--search sends one search. If MCP_SEARCH_ENABLED is false on the server, it is refused and costs nothing.
If search is on, it is PAID (one question embed and one rerank) and counts against the daily limit.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.auth import TOKENS_PATH, get_access_token
from agent.callback import AuthError
from agent.config import load_env
from agent.tools import InfraError, Limiter, connect_http, discover_tools, run_tool

ALWAYS_REFRESH_S = 10**9  # more than any token has left, so get_access_token must refresh
SEARCH = {"query": "What is the absolute maximum supply voltage of the LM35?", "datasheet": "LM35", "num_results": 3}


def check_tokens() -> str:
    print("1. Login (or the saved token)")
    first = get_access_token()
    print(f"   got a token; saved to {TOKENS_PATH.name}")
    print(f"2. Ask again: same token reused = {get_access_token() == first}")
    refreshed = get_access_token(min_left_s=ALWAYS_REFRESH_S)
    print(f"3. Forced refresh: a different token came back = {refreshed != first}")
    print("   (if a browser page opened in step 3, the refresh was refused and this was a new login)")
    return refreshed


async def check_server(url: str, token: str, search: bool) -> None:
    print("4. A fake token must be refused")
    try:
        async with connect_http(url, "not.a.token") as mcp:
            await discover_tools(mcp)
        print("   FAILED: the server accepted it")
    except InfraError as error:
        print(f"   refused: {error}")

    print("5. Connect with the real token and list the tools")
    async with connect_http(url, token) as mcp:
        for tool in await discover_tools(mcp):
            spec = tool["toolSpec"]
            print(f"   {spec['name']}: inputs {sorted(spec['inputSchema']['json']['properties'])}")
        if search:
            print("6. One search")
            outcome = await run_tool(mcp, "search_datasheets", SEARCH, Limiter(21))
            pages = [(p["datasheet"], p["page"]) for p in (outcome.data or {}).get("passages", [])]
            print(f"   error={outcome.is_error} tool_s={outcome.tool_s:.1f} waited_s={outcome.waited_s:.1f} pages={pages}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", help="the server's /mcp address (default: MCP_SCOPE without /search)")
    parser.add_argument("--search", action="store_true", help="also send one search (paid if search is on)")
    args = parser.parse_args()
    load_env()
    url = args.url or os.environ.get("MCP_SCOPE", "").removesuffix("/search")
    try:
        asyncio.run(check_server(url, check_tokens(), args.search))
    except (AuthError, InfraError) as error:
        print(f"   STOPPED: {type(error).__name__}: {error}")
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
