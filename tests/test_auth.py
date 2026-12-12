"""Layer 2: the access token. Cognito, the browser and the clock are fakes. All tokens here are made up."""

import base64
import hashlib
import http.client
import json
import logging
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent import auth, callback
from agent.auth import TokenRefused, browser_login, get_access_token, post_token, save_tokens
from agent.callback import AuthError, wait_for_code
from tests.fakes import FakeCognito, error_texts

NOW = 1_000_000.0
DOMAIN = "https://fake-domain.example"
SCOPE = "fake-api/search"
CODE = "FAKE-LOGIN-CODE"
OLD = {"access_token": "FAKE-ACCESS-OLD", "refresh_token": "FAKE-REFRESH-OLD"}
REFRESHED = {"access_token": "FAKE-ACCESS-NEW", "id_token": "FAKE-ID-NEW", "expires_in": 3600, "token_type": "Bearer"}
LOGGED_IN = REFRESHED | {"access_token": "FAKE-ACCESS-LOGIN", "refresh_token": "FAKE-REFRESH-LOGIN"}


@pytest.fixture(autouse=True)
def tokens_path(tmp_path, monkeypatch):
    """No test may touch the real token file, Cognito or a browser."""
    path = tmp_path / "tokens.json"
    monkeypatch.setattr(auth, "TOKENS_PATH", path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected call to Cognito"))
    monkeypatch.setattr(webbrowser, "open", lambda *a, **k: pytest.fail("unexpected browser login"))
    monkeypatch.setenv("MCP_COGNITO_DOMAIN", DOMAIN)
    monkeypatch.setenv("MCP_COGNITO_CLIENT_IDS", "fake-client-1,fake-client-2")
    monkeypatch.setenv("MCP_SCOPE", SCOPE)
    return path


@pytest.fixture
def fixed_time(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: NOW)


@pytest.fixture
def cognito(monkeypatch):
    """cognito(reply, ...) stores the replies of the token endpoint."""

    def install(*replies):
        fake = FakeCognito(*replies)
        monkeypatch.setattr(urllib.request, "urlopen", fake.urlopen)
        return fake

    return install


class Browser:
    """Records the login URLs opened and the states waited for."""

    def __init__(self):
        self.urls = []
        self.states = []

    def open(self, url, *args, **kwargs):
        self.urls.append(url)
        return True

    def wait_for_code(self, state):
        self.states.append(state)
        return CODE

    def query(self):
        return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.urls[0]).query))


@pytest.fixture
def browser(monkeypatch):
    fake = Browser()
    monkeypatch.setattr(webbrowser, "open", fake.open)
    monkeypatch.setattr(auth, "wait_for_code", fake.wait_for_code)
    return fake


def write_tokens(path, left_s=3600, **changes):
    path.write_text(json.dumps(OLD | {"expires_at": NOW + left_s} | changes), encoding="utf-8")


def read_tokens(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def shown(capsys, caplog):
    """shown(error) is all the text a person could see: the error with its causes, the output and the log."""
    caplog.set_level(logging.DEBUG)

    def collect(error=None):
        captured = capsys.readouterr()
        return (error_texts(error) if error else "") + captured.out + captured.err + caplog.text

    return collect


# post_token


def test_post_token_sends_a_form(cognito):
    fake = cognito(REFRESHED)
    fields = {"grant_type": "refresh_token", "refresh_token": "FAKE/REFRESH+1 =&"}
    assert post_token(DOMAIN, fields) == REFRESHED
    assert fake.urls == [f"{DOMAIN}/oauth2/token"]
    assert fake.forms == [fields]


def test_http_400_is_a_refused_token(cognito, shown):
    cognito((400, {"error": "invalid_grant", "error_description": "FAKE-BODY-DETAIL"}))
    with pytest.raises(TokenRefused) as caught:
        post_token(DOMAIN, {"refresh_token": "FAKE-REFRESH-OLD", "code": CODE, "code_verifier": "FAKE-VERIFIER"})
    assert "400" in str(caught.value)
    assert "invalid_grant" in str(caught.value)
    text = shown(caught.value)
    for hidden in ("FAKE-BODY-DETAIL", "FAKE-REFRESH-OLD", CODE, "FAKE-VERIFIER"):
        assert hidden not in text


@pytest.mark.parametrize("body", [b"", b"<html>FAKE-BODY-DETAIL</html>", b"[]"])
def test_http_400_without_a_readable_error_field(cognito, shown, body):
    cognito((400, body))
    with pytest.raises(TokenRefused, match="400") as caught:
        post_token(DOMAIN, {})
    assert "FAKE-BODY-DETAIL" not in shown(caught.value)


@pytest.mark.parametrize(
    "reply",
    [
        (401, {"error": "invalid_client", "detail": "FAKE-ACCESS-LEAK"}),
        (500, b"FAKE-ACCESS-LEAK"),
        (503, b""),
        urllib.error.URLError("no route to host"),
        {},
        [],
        {"refresh_token": "FAKE-ACCESS-LEAK"},
        b"<html>FAKE-ACCESS-LEAK</html>",
        b"",
    ],
)
def test_other_failures_are_not_a_refused_token(cognito, shown, reply):
    cognito(reply)
    with pytest.raises(AuthError) as caught:
        post_token(DOMAIN, {"refresh_token": "FAKE-REFRESH-OLD"})
    assert not isinstance(caught.value, TokenRefused)
    text = shown(caught.value)
    assert "FAKE-ACCESS-LEAK" not in text
    assert "FAKE-REFRESH-OLD" not in text


# browser_login


def test_browser_login_uses_pkce_and_returns_the_whole_reply(cognito, browser, shown):
    fake = cognito(LOGGED_IN)
    assert browser_login(DOMAIN, "fake-client-1", SCOPE) == LOGGED_IN

    assert browser.urls[0].startswith(f"{DOMAIN}/")
    query = browser.query()
    assert query["response_type"] == "code"
    assert query["client_id"] == "fake-client-1"
    assert query["redirect_uri"] == callback.CALLBACK
    assert query["scope"] == f"openid {SCOPE}"
    assert query["code_challenge_method"] == "S256"
    assert browser.states == [query["state"]]

    (form,) = fake.forms
    verifier = form.pop("code_verifier")
    assert form == {
        "grant_type": "authorization_code",
        "client_id": "fake-client-1",
        "code": CODE,
        "redirect_uri": callback.CALLBACK,
    }
    assert 43 <= len(verifier) <= 128  # the lengths PKCE (RFC 7636) allows
    digest = hashlib.sha256(verifier.encode()).digest()
    assert query["code_challenge"] == base64.urlsafe_b64encode(digest).decode().rstrip("=")

    text = shown()
    for hidden in (verifier, CODE, "FAKE-ACCESS-LOGIN", "FAKE-REFRESH-LOGIN", "FAKE-ID-NEW"):
        assert hidden not in text


def test_every_login_has_its_own_state_and_verifier(cognito, browser):
    fake = cognito(LOGGED_IN, LOGGED_IN)
    for _ in range(2):
        browser_login(DOMAIN, "fake-client-1", SCOPE)
    assert browser.states[0] != browser.states[1]
    assert fake.forms[0]["code_verifier"] != fake.forms[1]["code_verifier"]


def test_failed_login_shows_no_code_or_verifier(cognito, browser, shown):
    fake = cognito((400, {"error": "invalid_grant"}))
    with pytest.raises(TokenRefused) as caught:
        browser_login(DOMAIN, "fake-client-1", SCOPE)
    text = shown(caught.value)
    assert CODE not in text
    assert fake.forms[0]["code_verifier"] not in text


# save_tokens


def test_saved_file_holds_exactly_three_fields(tokens_path, fixed_time):
    saved = save_tokens(LOGGED_IN)
    assert saved == {
        "access_token": "FAKE-ACCESS-LOGIN",
        "refresh_token": "FAKE-REFRESH-LOGIN",
        "expires_at": NOW + 3600,
    }
    assert read_tokens(tokens_path) == saved


def test_old_refresh_token_is_kept_when_the_reply_has_none(tokens_path, fixed_time):
    write_tokens(tokens_path)
    saved = save_tokens(REFRESHED)
    assert saved == {"access_token": "FAKE-ACCESS-NEW", "refresh_token": "FAKE-REFRESH-OLD", "expires_at": NOW + 3600}
    assert read_tokens(tokens_path) == saved


def test_new_refresh_token_replaces_the_old_one(tokens_path, fixed_time):
    write_tokens(tokens_path)
    assert save_tokens(LOGGED_IN)["refresh_token"] == "FAKE-REFRESH-LOGIN"
    assert read_tokens(tokens_path)["refresh_token"] == "FAKE-REFRESH-LOGIN"


def test_path_argument_is_used(tmp_path, tokens_path, fixed_time):
    other = tmp_path / "other.json"
    write_tokens(other, refresh_token="FAKE-REFRESH-OTHER")
    saved = save_tokens(REFRESHED, other)
    assert saved["refresh_token"] == "FAKE-REFRESH-OTHER"
    assert read_tokens(other) == saved
    assert not tokens_path.exists()


# get_access_token


def test_two_minutes_is_the_default_margin():
    assert auth.MIN_LEFT_S == 120


def test_saved_token_is_reused(tokens_path, fixed_time):
    write_tokens(tokens_path, left_s=121)
    assert get_access_token() == "FAKE-ACCESS-OLD"


@pytest.mark.parametrize("left_s", [120, 119, 0, -5000])
def test_token_at_or_under_the_margin_is_refreshed(tokens_path, fixed_time, cognito, left_s):
    write_tokens(tokens_path, left_s=left_s)
    fake = cognito(REFRESHED)
    assert get_access_token() == "FAKE-ACCESS-NEW"
    assert fake.forms == [{"grant_type": "refresh_token", "client_id": "fake-client-1", "refresh_token": "FAKE-REFRESH-OLD"}]
    assert read_tokens(tokens_path) == {
        "access_token": "FAKE-ACCESS-NEW",
        "refresh_token": "FAKE-REFRESH-OLD",
        "expires_at": NOW + 3600,
    }


@pytest.mark.parametrize(("left_s", "expected"), [(601, "FAKE-ACCESS-OLD"), (600, "FAKE-ACCESS-NEW")])
def test_the_margin_is_an_argument(tokens_path, fixed_time, cognito, left_s, expected):
    write_tokens(tokens_path, left_s=left_s)
    cognito(REFRESHED)
    assert get_access_token(min_left_s=600) == expected


def test_the_refreshed_token_is_reused_next_time(tokens_path, fixed_time, cognito):
    write_tokens(tokens_path, left_s=0)
    fake = cognito(REFRESHED)
    assert get_access_token() == "FAKE-ACCESS-NEW"
    assert get_access_token() == "FAKE-ACCESS-NEW"
    assert len(fake.forms) == 1


def test_refused_refresh_opens_the_browser(tokens_path, fixed_time, cognito, browser, shown):
    write_tokens(tokens_path, left_s=0)
    fake = cognito((400, {"error": "invalid_grant"}), LOGGED_IN)
    assert get_access_token() == "FAKE-ACCESS-LOGIN"
    assert [form["grant_type"] for form in fake.forms] == ["refresh_token", "authorization_code"]
    assert read_tokens(tokens_path)["refresh_token"] == "FAKE-REFRESH-LOGIN"
    text = shown()
    for hidden in (*OLD.values(), "FAKE-ACCESS-LOGIN", "FAKE-REFRESH-LOGIN", CODE, fake.forms[1]["code_verifier"]):
        assert hidden not in text


@pytest.mark.parametrize("failure", [(500, b""), urllib.error.URLError("no route to host"), TimeoutError(), {}])
def test_other_refresh_failures_do_not_open_the_browser(tokens_path, fixed_time, cognito, shown, failure):
    write_tokens(tokens_path, left_s=0)
    before = read_tokens(tokens_path)
    cognito(failure)
    with pytest.raises(AuthError) as caught:
        get_access_token()
    assert not isinstance(caught.value, TokenRefused)
    assert read_tokens(tokens_path) == before
    text = shown(caught.value)
    assert not any(token in text for token in OLD.values())


def test_no_saved_file_opens_the_browser(tokens_path, fixed_time, cognito, browser):
    cognito(LOGGED_IN)
    assert get_access_token() == "FAKE-ACCESS-LOGIN"
    assert browser.query()["client_id"] == "fake-client-1"  # the first of the list
    assert browser.query()["scope"] == f"openid {SCOPE}"
    assert read_tokens(tokens_path)["access_token"] == "FAKE-ACCESS-LOGIN"


@pytest.mark.parametrize("content", [b"", b"not json", b"{", b"[]", b"{}", b"null", b"\xff\xfe\x00"])
def test_corrupt_file_opens_the_browser(tokens_path, fixed_time, cognito, browser, content):
    tokens_path.write_bytes(content)
    cognito(LOGGED_IN)
    assert get_access_token() == "FAKE-ACCESS-LOGIN"
    assert read_tokens(tokens_path)["refresh_token"] == "FAKE-REFRESH-LOGIN"


@pytest.mark.parametrize("saved", [{"refresh_token": None}, {}])
def test_expired_token_without_a_refresh_token_opens_the_browser(tokens_path, fixed_time, cognito, browser, saved):
    tokens_path.write_text(json.dumps({"access_token": "FAKE-ACCESS-OLD", "expires_at": NOW} | saved), encoding="utf-8")
    fake = cognito(LOGGED_IN)
    assert get_access_token() == "FAKE-ACCESS-LOGIN"
    assert [form["grant_type"] for form in fake.forms] == ["authorization_code"]


@pytest.mark.parametrize("name", ["MCP_COGNITO_DOMAIN", "MCP_COGNITO_CLIENT_IDS", "MCP_SCOPE"])
def test_missing_setting_is_named(monkeypatch, name):
    monkeypatch.delenv(name)
    with pytest.raises(AuthError, match=name):
        get_access_token()


# The callback page


class Waiting:
    """wait_for_code running in a thread, so the test can play the browser."""

    def __init__(self, port, state):
        self.port = port
        pool = ThreadPoolExecutor(1)
        self.result = pool.submit(wait_for_code, state)
        pool.shutdown(wait=False)
        time.sleep(0.1)  # normally enough for the server to start; visit() tries again if not

    def visit(self, path):
        deadline = time.monotonic() + 10
        while True:
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                connection.request("GET", path)
                response = connection.getresponse()
                response.read()
                return response.status
            except ConnectionRefusedError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
            finally:
                connection.close()

    def finish(self):
        """The code, or the error wait_for_code raised."""
        return self.result.result(timeout=15)


@pytest.fixture
def waiting(monkeypatch):
    """waiting() starts wait_for_code("good-state") on a free port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(callback, "CALLBACK_PORT", port)
    monkeypatch.setattr(callback, "LOGIN_WAIT_S", 10)
    return lambda: Waiting(port, "good-state")


def test_callback_returns_the_code(waiting, shown):
    login = waiting()
    assert login.visit("/callback?code=FAKE%2FLOGIN%2BCODE&state=good-state") == 200
    assert login.finish() == "FAKE/LOGIN+CODE"
    text = shown()
    assert "FAKE/LOGIN+CODE" not in text
    assert "FAKE%2FLOGIN%2BCODE" not in text


def test_other_paths_get_404_and_the_wait_goes_on(waiting):
    login = waiting()
    assert login.visit("/favicon.ico") == 404
    assert login.visit(f"/?code={CODE}&state=good-state") == 404
    assert login.visit(f"/callback?code={CODE}&state=good-state") == 200
    assert login.finish() == CODE


@pytest.mark.parametrize(
    "query",
    [
        f"code={CODE}&state=wrong-state",
        f"code={CODE}",
        "error=access_denied&state=good-state",
        "state=good-state",
        "code=&state=good-state",
    ],
)
def test_bad_callback_is_an_auth_error(waiting, shown, query):
    login = waiting()
    login.visit(f"/callback?{query}")
    with pytest.raises(AuthError) as caught:
        login.finish()
    assert CODE not in shown(caught.value)


def test_a_second_login_cannot_share_the_port(waiting):
    login = waiting()
    assert login.visit("/favicon.ico") == 404  # the first login is listening
    with pytest.raises(AuthError, match="Could not listen"):
        wait_for_code("other-state")
    login.visit(f"/callback?code={CODE}&state=good-state")
    assert login.finish() == CODE


def test_waiting_too_long_is_an_auth_error(waiting, monkeypatch):
    monkeypatch.setattr(callback, "LOGIN_WAIT_S", 1)
    with pytest.raises(AuthError):
        waiting().finish()
