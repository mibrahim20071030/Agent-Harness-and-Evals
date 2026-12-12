"""The access token for the deployed MCP server: reuse the saved one, else refresh it, else log in.

Cognito's token endpoint (Amazon Cognito developer guide, "Token endpoint" page, checked 2026-12-12):
a public client must send client_id with the refresh token; a new refresh token comes back only when
rotation is on; a refused request is HTTP 400 with {"error": "invalid_grant"} or a similar code.
"""

import base64
import hashlib
import http.client
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

from agent.callback import CALLBACK, AuthError, wait_for_code
from agent.config import ROOT

TOKENS_PATH = ROOT / ".tokens.json"
MIN_LEFT_S = 120


class TokenRefused(AuthError):
    """Cognito answered HTTP 400, for example invalid_grant for an expired refresh token."""


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def post_token(domain: str, fields: dict) -> dict:
    """Send one request to the token endpoint and return Cognito's reply.

    Errors use `from None` because the hidden exception can hold the reply body.
    """
    request = urllib.request.Request(
        f"{domain}/oauth2/token",
        data=urllib.parse.urlencode(fields).encode(),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            reply = json.loads(response.read())
    except urllib.error.HTTPError as error:
        if error.code == 400:
            raise TokenRefused(f"Cognito refused the token request: HTTP 400 {_error_code(error)}") from None
        raise AuthError(f"The token request failed: HTTP {error.code}") from None
    except (OSError, http.client.HTTPException) as error:  # URLError and TimeoutError are OSErrors
        raise AuthError(f"Could not reach the token endpoint: {type(error).__name__}") from None
    except ValueError:
        raise AuthError("The token endpoint's reply was not JSON.") from None
    if not isinstance(reply, dict):
        raise AuthError("The token endpoint's reply was not a JSON object.")
    if not reply.get("access_token"):
        raise AuthError(f"The token endpoint's reply had no access_token. It held: {', '.join(sorted(reply))}")
    return reply


def _error_code(error: urllib.error.HTTPError) -> str:
    """The `error` field of Cognito's JSON error reply, and nothing else from the body."""
    try:
        body = json.loads(error.read())
    except (OSError, http.client.HTTPException, ValueError):
        body = None
    code = body.get("error") if isinstance(body, dict) else None
    return code if isinstance(code, str) else "(no error code)"


def browser_login(domain: str, client_id: str, scope: str) -> dict:
    """Log in through the browser (authorization code with PKCE) and return the whole token reply."""
    verifier = b64url(secrets.token_bytes(32))
    challenge = b64url(hashlib.sha256(verifier.encode()).digest())
    state = b64url(secrets.token_bytes(16))
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": CALLBACK,
        "scope": f"openid {scope}",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    url = f"{domain}/oauth2/authorize?{urllib.parse.urlencode(params)}"
    print("Opening the Cognito login page in your browser. If it does not open, paste this address:\n" + url)
    webbrowser.open(url)
    code = wait_for_code(state)
    return post_token(
        domain,
        {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "redirect_uri": CALLBACK,
            "code_verifier": verifier,
        },
    )


def _read_tokens(path: Path) -> dict:
    """The saved tokens, or {} if the file is missing or damaged."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def save_tokens(tokens: dict, path: Path | None = None) -> dict:
    """Save a token reply, keeping the old refresh token if the reply has none. The ID token is not saved."""
    path = path or TOKENS_PATH
    saved = {
        "access_token": tokens["access_token"],
        "refresh_token": tokens.get("refresh_token") or _read_tokens(path).get("refresh_token"),
        "expires_at": time.time() + tokens.get("expires_in", 3600),
    }
    path.write_text(json.dumps(saved), encoding="utf-8")
    return saved


def _setting(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise AuthError(f"{name} is not set. Add it to .env.")
    return value


def _client_id() -> str:
    """The first client ID in MCP_COGNITO_CLIENT_IDS, which is a comma-separated list."""
    for client_id in _setting("MCP_COGNITO_CLIENT_IDS").split(","):
        if client_id.strip():
            return client_id.strip()
    raise AuthError("MCP_COGNITO_CLIENT_IDS holds no client ID.")


def get_access_token(min_left_s: float = MIN_LEFT_S) -> str:
    """A token with more than min_left_s seconds left: the saved one, else a refreshed one, else a new login."""
    saved = _read_tokens(TOKENS_PATH)
    expires_at = saved.get("expires_at")
    if saved.get("access_token") and isinstance(expires_at, int | float) and expires_at - time.time() > min_left_s:
        return saved["access_token"]

    domain, client_id, scope = _setting("MCP_COGNITO_DOMAIN").rstrip("/"), _client_id(), _setting("MCP_SCOPE")
    if saved.get("refresh_token"):
        fields = {"grant_type": "refresh_token", "client_id": client_id, "refresh_token": saved["refresh_token"]}
        try:
            return save_tokens(post_token(domain, fields))["access_token"]
        except TokenRefused:  # expired or revoked: only a new login helps. Other errors are not caught.
            print("The saved login is no longer valid.")
    return save_tokens(browser_login(domain, client_id, scope))["access_token"]
