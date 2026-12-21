"""JSON-fetch-with-retries against the NEMAR data endpoint.

This module owns the HTTP transport primitive every metadata read shares:
issue a JSON ``GET``, classify the response against the configured
:class:`~nemar._retry.RetryPolicy`, validate the final URL against the
configured :class:`~nemar._endpoint.DataEndpoint` after any redirects,
and reshape exhausted retries into a :class:`TransportError` whose
message names what the caller was trying to do.

The two control-flow exception types this loop raises
(:class:`~nemar._retry._RetryableError` and
:class:`~nemar._retry._RetryFreshError`) now live in
:mod:`nemar._retry` and are imported below. They are shared with the
per-file streaming loop in :mod:`nemar._streaming`, so both retry loops
speak the same vocabulary without importing each other. ``fetch_json``
only ever raises :class:`~nemar._retry._RetryableError`; the
``_RetryFreshError`` subclass is the streaming loop's partial-bytes-reset
signal. Both names stay underscored: they are internal to the transport +
transfer collaboration and users of the public API never see them.
"""

from __future__ import annotations

import gzip
import json
import time
import zlib
from typing import Any

import httpx
from tqdm.auto import tqdm

from nemar._endpoint import DataEndpoint
from nemar._retry import RetryPolicy, _RetryableError, parse_retry_after
from nemar.errors import TransportError


def fetch_json(
    client: httpx.Client,
    *,
    url: str,
    what: str,
    policy: RetryPolicy,
    endpoint: DataEndpoint | None = None,
    redirect_origins: tuple[DataEndpoint, ...] = (),
    gunzip: bool = False,
) -> Any:
    """Fetch ``url`` as JSON, retrying per ``policy``.

    The loop classifies each attempt:

    * Retryable HTTP status (per ``policy.retryable_status``): retry,
      sleeping for ``policy.next_delay`` between attempts. After the
      final attempt, reshape into a :class:`TransportError` whose message
      starts with ``"Retryable error when {what}"``.
    * Non-retryable HTTP error: reshape immediately into a
      :class:`TransportError` whose message starts with ``"Error when
      {what}: HTTP {status} {detail}"``.
    * Retryable transport exception (per ``policy.retryable_exceptions``):
      retry; on exhaustion reshape into ``"Network error when {what}: ..."``.
    * ``json.JSONDecodeError`` / ``UnicodeDecodeError``: reshape
      immediately into ``"Invalid JSON when {what}: {url}"``.
    * A corrupt compressed body (``Content-Encoding: gzip``, or a raw gzip
      body with ``gunzip=True``): reshape immediately into ``"Invalid
      compressed body when {what}: {url}"``. Not retried: the bytes
      themselves are bad, and truncation in transit is a retryable read error.

    ``gunzip=True`` also accepts a body that is itself gzip data, as a
    static ``.json.gz`` served without ``Content-Encoding`` would be.

    On success the final URL (after any redirects) is validated against
    ``endpoint`` when one is supplied. This is the redirect-origin
    invariant the rest of the client relies on: ``httpx`` with
    ``follow_redirects=True`` would otherwise let a 302 to another host
    silently bypass the ``data.nemar.org``-only scope. ``redirect_origins``
    lists extra origins a redirect may land on for this one fetch.

    Callers always pass a configured ``policy``; there is no implicit
    default here. The orchestrator builds one from
    :meth:`RetryPolicy.default` and
    :meth:`RetryPolicy.with_attempts` once per request.
    """
    last_attempt = policy.max_attempts - 1
    for attempt in range(policy.max_attempts):
        retry_after: float | None = None
        try:
            response = client.get(url)
            if policy.should_retry_status(response.status_code):
                # Honour a server-advised Retry-After (common on 429/503
                # rate limiting) in preference to the computed backoff.
                retry_after = parse_retry_after(response.headers.get("retry-after"))
                raise _RetryableError(f"HTTP {response.status_code}")
            if response.is_error:
                detail = _response_detail(response)
                raise TransportError(
                    f"Error when {what}: HTTP {response.status_code} {detail}",
                    status_code=response.status_code,
                )
            # Validate the final URL after any redirects against the
            # configured data endpoint. ``httpx`` with ``follow_redirects=True``
            # would otherwise let a 302 to another host silently bypass the
            # ``data.nemar.org``-only scope.
            final_url = str(response.url)
            if endpoint is not None and not any(
                origin.contains(final_url) for origin in redirect_origins
            ):
                endpoint.assert_within(final_url)
            body = response.content
            if gunzip and body.startswith(b"\x1f\x8b"):  # gzip magic number
                return json.loads(gzip.decompress(body))
            return response.json()
        except policy.retryable_exceptions as exc:
            if attempt == last_attempt:
                raise TransportError(
                    f"Network error when {what}: {exc}"
                ) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise TransportError(f"Invalid JSON when {what}: {url}") from exc
        except (httpx.DecodingError, gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise TransportError(
                f"Invalid compressed body when {what}: {url}"
            ) from exc
        except _RetryableError as exc:
            if attempt == last_attempt:
                raise TransportError(
                    f"Retryable error when {what}: {exc}"
                ) from exc

        remaining = last_attempt - attempt
        tqdm.write(f"Retrying after failure when {what} ({remaining} retries remain).")
        delay = retry_after if retry_after is not None else policy.next_delay(attempt)
        time.sleep(delay)

    raise TransportError(f"Unexpected retry exhaustion when {what}.")


def _response_detail(response: httpx.Response) -> str:
    """Return a concise human-readable detail string for an error response.

    Tries ``payload["message"]`` / ``payload["error"]`` for JSON payloads,
    falls back to the JSON text (truncated), then to the plain text body
    (truncated). Used by :func:`fetch_json` when an HTTP status indicates
    an error and a single-line detail is wanted in the raised
    :class:`TransportError`.
    """
    try:
        payload = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        text = response.text.strip()
        return text[:300] if text else ""
    if isinstance(payload, dict):
        detail = payload.get("message") or payload.get("error")
        if detail:
            return str(detail)
    return json.dumps(payload)[:300]
