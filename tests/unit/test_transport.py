"""Tests for the JSON-fetch-with-retries transport primitive.

The transport module owns the retry loop, the redirect-origin check, the
JSON parse, and the exhausted-retry error reshaping. These tests pin the
contract: which HTTP results trigger a retry, which abort immediately,
and how the error messages are shaped.

Pure-transport tests use ``httpx.MockTransport`` for speed. The
integration suite covers the real-server path.
"""

from __future__ import annotations

import gzip
from unittest import mock
from unittest.mock import MagicMock

import httpx
import pytest

from nemar._endpoint import DataEndpoint
from nemar._retry import RetryPolicy, _RetryableError, _RetryFreshError
from nemar._transport import (
    _response_detail,
    fetch_json,
)
from nemar.errors import TransportError


def _one_shot_policy() -> RetryPolicy:
    """Return a policy that performs exactly one attempt (no retries)."""
    return RetryPolicy.default().with_attempts(0)


def _two_shot_policy() -> RetryPolicy:
    """Return a policy that performs one initial attempt plus one retry."""
    return RetryPolicy.default().with_attempts(1)


def test_fetch_json_returns_parsed_payload() -> None:
    """A 200 OK response is parsed and returned."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True}, request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        result = fetch_json(
            client,
            url="https://data.nemar.org/nm000132/",
            what="testing",
            policy=_one_shot_policy(),
        )

    assert result == {"ok": True}


def test_fetch_json_retries_after_500_then_succeeds() -> None:
    """A retryable HTTP status retries once before succeeding."""
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return httpx.Response(500, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    transport = httpx.MockTransport(handler)
    with mock.patch("nemar._transport.time.sleep"):
        with httpx.Client(transport=transport) as client:
            result = fetch_json(
                client,
                url="https://data.nemar.org/x",
                what="testing",
                policy=_two_shot_policy(),
            )

    assert result == {"ok": True}
    assert call_count["n"] == 2


def test_fetch_json_raises_immediately_on_404() -> None:
    """A non-retryable status raises with HTTP code in the message, no retry."""
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(404, json={"message": "not found"}, request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(RuntimeError, match="HTTP 404"):
            fetch_json(
                client,
                url="https://data.nemar.org/missing",
                what="testing",
                policy=_two_shot_policy(),
            )

    # 404 is not retryable, so only one attempt should happen.
    assert call_count["n"] == 1


def test_fetch_json_exhausts_retries_naming_what_string() -> None:
    """Exhausted retries raise RuntimeError naming the ``what`` string."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, request=request)

    transport = httpx.MockTransport(handler)
    with mock.patch("nemar._transport.time.sleep"):
        with httpx.Client(transport=transport) as client:
            with pytest.raises(RuntimeError, match="retrieving the manifest"):
                fetch_json(
                    client,
                    url="https://data.nemar.org/x",
                    what="retrieving the manifest",
                    policy=_one_shot_policy(),
                )


def test_fetch_json_rejects_off_origin_redirect() -> None:
    """A redirect to a non-NEMAR origin must raise the off-origin guard."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "data.nemar.org":
            return httpx.Response(
                302,
                headers={"location": "https://evil.example.com/nm000132/"},
                request=request,
            )
        return httpx.Response(200, json={"trap": True}, request=request)

    endpoint = DataEndpoint.from_url("https://data.nemar.org/")
    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport, follow_redirects=True) as client:
        with pytest.raises(
            RuntimeError,
            match="Refusing to fetch a URL outside the configured NEMAR",
        ):
            fetch_json(
                client,
                url="https://data.nemar.org/nm000132/",
                what="testing",
                policy=_one_shot_policy(),
                endpoint=endpoint,
            )


def test_fetch_json_error_carries_status_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(413, json={"error": "too many"}, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(TransportError) as excinfo:
            fetch_json(
                client,
                url="https://data.nemar.org/x",
                what="testing",
                policy=_one_shot_policy(),
            )
    assert excinfo.value.status_code == 413


def test_fetch_json_allows_redirect_to_listed_origin() -> None:
    """``redirect_origins`` widens the post-redirect check for one fetch."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "data.nemar.org":
            return httpx.Response(
                302,
                headers={"location": "https://bucket.example.com/x.json"},
                request=request,
            )
        return httpx.Response(200, json={"ok": True}, request=request)

    with httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as client:
        result = fetch_json(
            client,
            url="https://data.nemar.org/x",
            what="testing",
            policy=_one_shot_policy(),
            endpoint=DataEndpoint.from_url("https://data.nemar.org/"),
            redirect_origins=(DataEndpoint.from_url("https://bucket.example.com"),),
        )
    assert result == {"ok": True}


def test_fetch_json_reshapes_corrupt_content_encoding() -> None:
    """A corrupt ``Content-Encoding: gzip`` body is a TransportError, not retried."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            headers={"content-encoding": "gzip"},
            stream=httpx.ByteStream(b"\x1f\x8b" + b"\x00" * 20),
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(
            TransportError, match="Invalid compressed body when testing"
        ):
            fetch_json(
                client,
                url="https://data.nemar.org/files.json.gz",
                what="testing",
                policy=_two_shot_policy(),
            )
    assert calls["n"] == 1


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (gzip.compress(b'[{"path": "a"}]'), [{"path": "a"}]),
        (b'[{"path": "a"}]', [{"path": "a"}]),
    ],
)
def test_fetch_json_gunzip_accepts_raw_gzip_or_plain(body, expected) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = fetch_json(
            client,
            url="https://data.nemar.org/files.json.gz",
            what="testing",
            policy=_one_shot_policy(),
            gunzip=True,
        )
    assert result == expected


@pytest.mark.parametrize(
    "body",
    [
        gzip.compress(b"[1, 2, 3]")[:-12],  # truncated stream
        b"\x1f\x8b" + b"\x00" * 20,  # gzip magic, garbage header
    ],
)
def test_fetch_json_gunzip_reports_corrupt_raw_gzip(body: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(
            TransportError, match="Invalid compressed body when testing"
        ):
            fetch_json(
                client,
                url="https://data.nemar.org/files.json.gz",
                what="testing",
                policy=_one_shot_policy(),
                gunzip=True,
            )


def test_fetch_json_gunzip_refuses_body_over_the_cap(monkeypatch) -> None:
    monkeypatch.setattr("nemar._transport._MAX_GUNZIP_BYTES", 10)
    body = gzip.compress(b"[" + b"0, " * 100 + b"0]")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(
            TransportError, match="Invalid compressed body when testing"
        ):
            fetch_json(
                client,
                url="https://data.nemar.org/files.json.gz",
                what="testing",
                policy=_one_shot_policy(),
                gunzip=True,
            )


def test_fetch_json_reshapes_other_httpx_errors() -> None:
    """TooManyRedirects (not retryable) becomes a TransportError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302, headers={"location": str(request.url)}, request=request
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as client:
        with pytest.raises(TransportError, match="Error when testing") as excinfo:
            fetch_json(
                client,
                url="https://data.nemar.org/x",
                what="testing",
                policy=_one_shot_policy(),
            )
    assert isinstance(excinfo.value.__cause__, httpx.TooManyRedirects)


def test_fetch_json_retry_exhaustion_carries_status_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, request=request)

    with mock.patch("nemar._transport.time.sleep"):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(TransportError, match="Retryable error") as excinfo:
                fetch_json(
                    client,
                    url="https://data.nemar.org/x",
                    what="testing",
                    policy=_two_shot_policy(),
                )
    assert excinfo.value.status_code == 503


def test_fetch_json_http_error_with_non_utf8_body_keeps_status() -> None:
    """A proxy's latin-1 error page still yields the HTTP status."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            413, content="<h1>Trop grand é</h1>".encode("latin-1"), request=request
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(TransportError, match="HTTP 413") as excinfo:
            fetch_json(
                client,
                url="https://data.nemar.org/x",
                what="testing",
                policy=_one_shot_policy(),
            )
    assert excinfo.value.status_code == 413


def test_fetch_json_reports_non_utf8_body_as_invalid_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"a": "\xff"}', request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(TransportError, match="Invalid JSON when testing"):
            fetch_json(
                client,
                url="https://data.nemar.org/x",
                what="testing",
                policy=_one_shot_policy(),
            )


def test_fetch_json_reports_invalid_json_with_what_and_url() -> None:
    """A JSON decode error mentions both the ``what`` string and the URL."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json", request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(RuntimeError, match="Invalid JSON when testing"):
            fetch_json(
                client,
                url="https://data.nemar.org/x",
                what="testing",
                policy=_one_shot_policy(),
            )


def test_fetch_json_retries_after_connect_timeout() -> None:
    """``httpx.ConnectTimeout`` is treated as retryable per the policy."""
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise httpx.ConnectTimeout("simulated")
        return httpx.Response(200, json={"ok": True}, request=request)

    transport = httpx.MockTransport(handler)
    with mock.patch("nemar._transport.time.sleep"):
        with httpx.Client(transport=transport) as client:
            result = fetch_json(
                client,
                url="https://data.nemar.org/x",
                what="testing",
                policy=_two_shot_policy(),
            )

    assert result == {"ok": True}
    assert call_count["n"] == 2


def test_fetch_json_reports_network_error_on_exhausted_retries() -> None:
    """A transport exception that exhausts retries becomes a RuntimeError."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed")

    transport = httpx.MockTransport(handler)
    with mock.patch("nemar._transport.time.sleep"):
        with httpx.Client(transport=transport) as client:
            with pytest.raises(RuntimeError, match="Network error when testing"):
                fetch_json(
                    client,
                    url="https://data.nemar.org/x",
                    what="testing",
                    policy=_one_shot_policy(),
                )


def test_fetch_json_runs_origin_check_on_success_path() -> None:
    """A 200 OK whose URL is off-origin is also rejected."""

    def handler(request: httpx.Request) -> httpx.Response:
        # No redirect: the request itself targets an off-origin URL.
        return httpx.Response(200, json={"x": 1}, request=request)

    endpoint = DataEndpoint.from_url("https://data.nemar.org/")
    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(
            RuntimeError,
            match="Refusing to fetch a URL outside the configured NEMAR",
        ):
            fetch_json(
                client,
                url="https://elsewhere.example.com/x",
                what="testing",
                policy=_one_shot_policy(),
                endpoint=endpoint,
            )


# ---------------------------------------------------------------------------
# Tests migrated from ``test_download_internals.py`` (retry-loop contract).
# ---------------------------------------------------------------------------


def test_fetch_json_recovers_after_retryable_status_via_mock_client() -> None:
    """Retryable HTTP statuses are retried before failing.

    Mirrors the legacy ``test_fetch_json_with_retries_recovers_after_retryable_status``
    test but against the new ``fetch_json`` signature.
    """
    client = MagicMock()
    client.get.side_effect = [
        httpx.Response(503, request=httpx.Request("GET", "https://example.org")),
        httpx.Response(
            200,
            json={"ok": True},
            request=httpx.Request("GET", "https://example.org"),
        ),
    ]

    with mock.patch("nemar._transport.time.sleep"):
        result = fetch_json(
            client,
            url="https://example.org",
            what="testing",
            policy=_two_shot_policy(),
        )

    assert result == {"ok": True}
    assert client.get.call_count == 2


@pytest.mark.parametrize(
    ("response_or_error", "message"),
    [
        pytest.param(
            httpx.ConnectError("connection failed"),
            "Network error",
            id="network-exception",
        ),
        pytest.param(
            httpx.Response(
                503,
                request=httpx.Request("GET", "https://example.org"),
            ),
            "Retryable error",
            id="retryable-status-exhausted",
        ),
        pytest.param(
            httpx.Response(
                404,
                json={"message": "gone"},
                request=httpx.Request("GET", "https://example.org"),
            ),
            "HTTP 404 gone",
            id="non-retryable-status",
        ),
    ],
)
def test_fetch_json_reports_failures(response_or_error, message) -> None:
    """Fetch failures are normalized by retry class.

    Migrated from ``test_fetch_json_with_retries_reports_failures``.
    """
    client = MagicMock()
    if isinstance(response_or_error, BaseException):
        client.get.side_effect = response_or_error
    else:
        client.get.return_value = response_or_error

    with pytest.raises(RuntimeError, match=message):
        fetch_json(
            client,
            url="https://example.org",
            what="testing",
            policy=_one_shot_policy(),
        )


def test_fetch_json_reports_invalid_json() -> None:
    """Invalid JSON responses include the requested URL.

    Migrated from ``test_fetch_json_with_retries_reports_invalid_json``.
    """
    client = MagicMock()
    client.get.return_value = httpx.Response(
        200,
        text="not-json",
        request=httpx.Request("GET", "https://example.org"),
    )

    with pytest.raises(RuntimeError, match="Invalid JSON"):
        fetch_json(
            client,
            url="https://example.org",
            what="testing",
            policy=_one_shot_policy(),
        )


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        pytest.param(
            httpx.Response(
                500,
                json={"message": "server exploded"},
                request=httpx.Request("GET", "https://example.org"),
            ),
            "server exploded",
            id="json-message",
        ),
        pytest.param(
            httpx.Response(
                500,
                json={"error": "version missing"},
                request=httpx.Request("GET", "https://example.org"),
            ),
            "version missing",
            id="json-error",
        ),
        pytest.param(
            httpx.Response(
                500,
                json=["bad"],
                request=httpx.Request("GET", "https://example.org"),
            ),
            '["bad"]',
            id="json-non-object",
        ),
        pytest.param(
            httpx.Response(
                500,
                text="server exploded",
                request=httpx.Request("GET", "https://example.org"),
            ),
            "server exploded",
            id="text",
        ),
        pytest.param(
            httpx.Response(
                500,
                text="",
                request=httpx.Request("GET", "https://example.org"),
            ),
            "",
            id="empty-text",
        ),
    ],
)
def test_response_detail_formats_endpoint_errors(response, expected) -> None:
    """Endpoint error details stay concise across JSON and text payloads.

    Migrated from ``test_response_detail_formats_endpoint_errors``.
    """
    assert _response_detail(response) == expected


# ---------------------------------------------------------------------------
# Control-flow signal types remain importable for the transfer collaboration.
# ---------------------------------------------------------------------------


def test_retry_fresh_error_is_subclass_of_retryable_error() -> None:
    """``_RetryFreshError`` is a ``_RetryableError`` so existing handlers match."""
    assert issubclass(_RetryFreshError, _RetryableError)


def test_fetch_json_honors_retry_after_header() -> None:
    """A 503/429 with ``Retry-After`` sleeps the advised delay, not the backoff."""
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return httpx.Response(503, headers={"Retry-After": "7"}, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    transport = httpx.MockTransport(handler)
    sleep = MagicMock()
    with mock.patch("nemar._transport.time.sleep", sleep):
        with httpx.Client(transport=transport) as client:
            result = fetch_json(
                client,
                url="https://data.nemar.org/x",
                what="testing",
                policy=_two_shot_policy(),
            )

    assert result == {"ok": True}
    assert call_count["n"] == 2
    sleep.assert_called_once_with(7.0)
