"""The local web page that receives the Cognito login code. Copied from Project 3's scripts/mcp_login.py."""

import http.server
import os
import time
import urllib.parse

CALLBACK_HOST, CALLBACK_PORT = "localhost", 8765
CALLBACK = f"http://{CALLBACK_HOST}:{CALLBACK_PORT}/callback"
LOGIN_WAIT_S = 300


class AuthError(RuntimeError):
    """A login or token failure. The message never holds a token, code or verifier."""


class _Server(http.server.HTTPServer):
    # On Windows, reusing the address would let two waiting logins share the port without an error.
    allow_reuse_address = os.name != "nt"


def wait_for_code(state: str) -> str:
    """Serve http://localhost:8765/callback until the browser brings the code back."""
    result = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        timeout = 5  # a browser may open a spare connection and send nothing; do not wait on it forever

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(url.query)
            if url.path != "/callback":
                self.send_response(404)
                self.end_headers()
                return
            result.update({key: values[0] for key, values in query.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Login received. You can close this tab and go back to the terminal.")

        def log_message(self, *args):  # keep the code out of the terminal log
            pass

    try:
        server = _Server((CALLBACK_HOST, CALLBACK_PORT), Handler)
    except OSError as error:
        raise AuthError(f"Could not listen on port {CALLBACK_PORT} for the login: {error}") from None
    server.timeout = min(5, LOGIN_WAIT_S)
    end = time.monotonic() + LOGIN_WAIT_S
    try:
        while not result and time.monotonic() < end:
            server.handle_request()
    finally:
        server.server_close()
    if not result:
        raise AuthError(f"No login came back within {LOGIN_WAIT_S} s.")
    if "error" in result:
        raise AuthError(f"Cognito refused the login: {result['error']} {result.get('error_description', '')}")
    if result.get("state") != state:
        raise AuthError("The state value did not match: this callback was not from our login request.")
    if not result.get("code"):
        raise AuthError("The callback came back without a code. Run the script again.")
    return result["code"]
