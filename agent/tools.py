"""The MCP side of the agent: connect to the search server, list its tools and call them.

Client behaviour follows the installed mcp 2.3.0 source (mcp/client/client.py and
streamable_http.py). The tool format follows the Bedrock ToolSpecification API page
(docs.aws.amazon.com/bedrock). Both checked 2026-12-12.
"""

import asyncio
import copy
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 4
HTTP_RETRY_PAUSE_S = 5
DEFAULT_WAIT_S = 60  # when a "Wait about N seconds" message has no number

# How the server's messages start. Never search inside a message: a validation error can repeat the model's query.
STOP_MESSAGES = (
    "This search server is switched off",
    "This server's daily search limit",
    "Your login token has no user id",
)
TIMED_MESSAGES = ("Too many searches this minute", "The reranker is busy")  # these say how long to wait
RETRY_PAUSES_S = {
    "The search service is busy": 60,
    "AWS is limiting calls": 60,
    "The search models did not answer": 60,
    "The search service could not log in to its database": 60,
    "The database did not answer in time": 30,
    "This search ran out of time": 1,
}
RETRY_HTTP_CODES = (429, 502, 503, 504)

# The only clock and sleep in this file. Tests replace them.
_now = time.monotonic
_sleep = asyncio.sleep


class InfraError(RuntimeError):
    """A failure the model did not cause and cannot fix. It stops the run."""


@dataclass
class ToolOutcome:
    text: str
    data: dict | None
    is_error: bool
    cached: bool
    tool_s: float  # the final attempt only
    waited_s: float  # everything else: limiter spacing, pauses and failed attempts


# Connecting


@asynccontextmanager
async def connect_local(server=None):
    """Yield a client for a server in this process: the one given, else the real Project 3 server."""
    async with _open(Client(_real_server() if server is None else server)) as mcp:
        yield mcp


def _real_server():
    try:
        from datasheet_mcp.server import build_server, real_deps

        return build_server(real_deps())
    except ImportError as error:
        raise InfraError(
            "Could not import the search server. The datasheet-rag folder must be on PYTHONPATH "
            f"with its requirements installed ({error})"
        ) from error
    except Exception as error:  # noqa: BLE001  only the type, "from None": the text could hold a database setting
        raise InfraError(f"The search server could not be built: {type(error).__name__}") from None


@asynccontextmanager
async def connect_http(url: str, token: str):
    """Yield a client for the deployed server, sending the access token with every request."""
    if not re.fullmatch(r"[!-~]+", token):  # the HTTP library would repeat a bad header, token included, in its error
        raise InfraError("The access token is empty or holds characters a header cannot carry")
    http = httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {token}"},
        timeout=httpx2.Timeout(30, read=300),
        transport=_StatusTransport(_make_transport()),
    )
    async with http, _open(Client(streamable_http_client(url, http_client=http))) as mcp:
        yield mcp


@asynccontextmanager
async def _open(client: Client):
    """Enter the client and give errors their plain type back: the SDK's task groups wrap them in an ExceptionGroup."""
    connected = False
    raised = None  # what the caller's block raised
    plain = None  # what to raise in its place once unwrapped
    try:
        async with client as mcp:
            connected = True
            try:
                yield mcp
            except Exception as error:
                raised = error
                raise
    except (Exception, BaseExceptionGroup) as error:  # a plain CancelledError or KeyboardInterrupt passes through
        plain = _callers_error(error, raised)
        if plain is None:
            what = "The connection to the MCP server failed" if connected else "Could not connect to the MCP server"
            raise InfraError(f"{what}: {_describe(_flatten(error)[0])}") from error
    if plain is not None:  # raised out here so the group is not attached to it
        raise plain


def _callers_error(error: BaseException, raised: Exception | None) -> BaseException | None:
    """The error that belongs to the caller, or None if the connection itself failed."""
    for leaf in _flatten(error):
        if not isinstance(leaf, Exception):  # a KeyboardInterrupt that was wrapped
            return leaf
    return None if isinstance(raised, (MCPError, httpx2.HTTPError)) else raised


def _flatten(error: BaseException) -> list[BaseException]:
    """The single errors inside an error group, however deep."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for part in error.exceptions for leaf in _flatten(part)]
    return [error]


def _describe(error: BaseException) -> str:
    """Type and message. Some timeouts have an empty message, so the type is always given."""
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _make_transport() -> httpx2.AsyncBaseTransport:
    return httpx2.AsyncHTTPTransport()


class _StatusTransport(httpx2.AsyncBaseTransport):
    """Puts the HTTP status of a refusal in a JSON-RPC error body, and retries the connection's own requests.

    The SDK passes such a body on to the caller. Any other refusal reaches the caller as
    "Server returned an error response", with the status lost. A network failure becomes a 503,
    because otherwise it would close the whole connection. Tool calls are not retried here:
    run_tool does that, through the limiter.
    """

    def __init__(self, inner: httpx2.AsyncBaseTransport):
        self._inner = inner

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        body = await request.aread()
        attempts = 1 if body and json.loads(body).get("method") == "tools/call" else MAX_ATTEMPTS
        for _ in range(attempts - 1):
            response = await self._send(request)
            if response.status_code not in RETRY_HTTP_CODES:
                return response
            await _sleep(HTTP_RETRY_PAUSE_S)
        return await self._send(request)

    async def _send(self, request: httpx2.Request) -> httpx2.Response:
        try:
            response = await self._inner.handle_async_request(request)
            if response.headers.get("content-type", "").startswith("application/json"):
                await response.aread()  # read here, so a connection lost halfway is caught too
        except httpx2.TransportError as error:
            return _refusal(503, f"Network failure: {type(error).__name__}")
        status = response.status_code
        if status not in (401, 403, 429) and status < 500:
            return response
        await response.aclose()
        return _refusal(status, f"HTTP {status}")

    async def aclose(self) -> None:
        await self._inner.aclose()


def _refusal(status: int, message: str) -> httpx2.Response:
    return httpx2.Response(status, json={"jsonrpc": "2.0", "id": None, "error": {"code": status, "message": message}})


# Tools


async def discover_tools(mcp: Client) -> list[dict]:
    """The server's tools in the Converse toolSpec format."""
    page = await mcp.list_tools()
    tools = list(page.tools)
    while page.next_cursor is not None:
        page = await mcp.list_tools(cursor=page.next_cursor)
        tools += page.tools
    return [_tool_spec(tool) for tool in tools]


def _tool_spec(tool) -> dict:
    spec = {"name": tool.name, "inputSchema": {"json": tool.input_schema}}
    if tool.description:  # Converse refuses an empty description
        spec["description"] = tool.description
    return {"toolSpec": spec}


class Limiter:
    """Spaces out calls by interval_s, across every task that shares it."""

    def __init__(self, interval_s: float):
        self._interval_s = interval_s
        self._next_slot = None

    async def wait(self) -> float:
        """Wait for a free time slot and return the seconds waited."""
        now = _now()
        slot = now if self._next_slot is None else max(now, self._next_slot)
        self._next_slot = slot + self._interval_s  # reserved before sleeping, so no two tasks share a slot
        delay = slot - now
        if delay > 0:
            await _sleep(delay)
        return delay


class Cache:
    """Successful tool results, kept in one JSON file."""

    def __init__(self, path):
        self._path = Path(path)
        self._entries = json.loads(self._path.read_text(encoding="utf-8")) if self._path.is_file() else {}

    def get(self, name: str, arguments: dict) -> dict | None:
        return copy.deepcopy(self._entries.get(_cache_key(name, arguments)))

    def put(self, name: str, arguments: dict, text: str, data: dict | None) -> None:
        self._entries[_cache_key(name, arguments)] = {"text": text, "data": copy.deepcopy(data)}
        try:
            self._save()
        except OSError as error:  # on Windows, another program may have the file open; the next put saves it too
            log.warning("The tool cache could not be saved: %s", error)

    def _save(self) -> None:
        """Write a temporary file, then swap it in, so a crash never leaves a half-written cache."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(json.dumps(self._entries), encoding="utf-8")
            os.replace(temporary, self._path)
        finally:
            temporary.unlink(missing_ok=True)


def _cache_key(name: str, arguments: dict) -> str:
    return json.dumps([name, arguments], sort_keys=True)


async def run_tool(mcp: Client, name: str, arguments: dict, limiter: Limiter, cache: Cache | None = None) -> ToolOutcome:
    """Call one tool, with retries. The model's own mistakes come back as an error outcome; InfraError stops the run."""
    if not isinstance(arguments, dict):
        text = f"The arguments must be a JSON object, not {type(arguments).__name__}."
        return ToolOutcome(text, None, is_error=True, cached=False, tool_s=0.0, waited_s=0.0)
    hit = cache.get(name, arguments) if cache else None
    if hit:
        return ToolOutcome(hit["text"], hit["data"], is_error=False, cached=True, tool_s=0.0, waited_s=0.0)

    waited_s = 0.0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        waited_s += await limiter.wait()
        start = _now()
        text, data, is_error, pause_s = await _attempt(mcp, name, arguments)
        tool_s = _now() - start
        if pause_s is None:
            if cache and not is_error:
                cache.put(name, arguments, text, data)
            return ToolOutcome(text, data, is_error, cached=False, tool_s=tool_s, waited_s=waited_s)
        waited_s += tool_s
        if attempt < MAX_ATTEMPTS:
            await _sleep(pause_s)
            waited_s += pause_s
    raise InfraError(f"{name} still failed after {MAX_ATTEMPTS} attempts: {text}")


async def _attempt(mcp: Client, name: str, arguments: dict) -> tuple[str, dict | None, bool, float | None]:
    """One call: text, data, is_error, and the seconds to pause before a retry (None means do not retry)."""
    try:
        result = await mcp.call_tool(name, arguments)
    except MCPError as error:
        if error.code in RETRY_HTTP_CODES:
            return error.message, None, True, HTTP_RETRY_PAUSE_S
        raise InfraError(f"The MCP server refused the call to {name}: {error.message}") from error
    text = "\n".join(block.text for block in result.content if block.type == "text")
    if not result.is_error:
        return text, result.structured_content, False, None
    prefix = f"Error executing tool {name}"
    if text == prefix:  # the server hides the details of its own crash
        raise InfraError(f"The search server crashed: {text}")
    message = text.removeprefix(f"{prefix}: ")
    if message.startswith(STOP_MESSAGES):
        raise InfraError(message)
    return message, None, True, _retry_pause(message)


def _retry_pause(message: str) -> float | None:
    """Seconds to pause before trying again, or None if the model should see the message instead."""
    if message.startswith(TIMED_MESSAGES):
        wait = re.search(r"Wait about (\d+) second", message)
        return int(wait.group(1)) + 1 if wait else DEFAULT_WAIT_S
    for start, pause_s in RETRY_PAUSES_S.items():
        if message.startswith(start):
            return pause_s
    return None
