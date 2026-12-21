"""Tests for ``NEMARClient`` -- the long-lived metadata seam.

The client owns one ``httpx.Client`` against a configured ``DataEndpoint``
and exposes ``fetch_index`` / ``fetch_metadata`` / ``fetch_manifest`` as the
three metadata operations the orchestrator and the public helpers share.
These tests anchor the construction validation, the context-manager
lifecycle (one client owned, then closed), and the per-method error
translations -- in particular the "Requested X, but the NEMAR index
described Y" and "Version not published" wordings that other callers
already match against.
"""

from __future__ import annotations

import gzip
import json
from unittest import mock
from unittest.mock import MagicMock

import httpx
import pytest

from nemar._client import NEMARClient
from nemar._endpoint import DataEndpoint
from nemar._models import DatasetIndex, VersionManifest
from nemar.errors import EndpointError, TransportError
from tests.fixtures.factories import make_index


def _make_index_obj(
    *,
    dataset: str = "nm000132",
    metadata_url: str | None = "nm000132/metadata.json",
    versions: list[dict] | None = None,
) -> DatasetIndex:
    """Build a parsed DatasetIndex with control over ``metadata_url=None``.

    ``make_index`` substitutes a default when ``metadata_url=None``, so we
    drop the key from the payload after construction when the test wants
    the index to advertise no metadata document.
    """
    if versions is None:
        versions = [
            {"version": "v1.0.0", "manifest_url": "nm000132/v1.0.0/manifest.json"}
        ]
    payload = make_index(
        dataset=dataset, metadata_url=metadata_url, versions=versions
    )
    if metadata_url is None:
        payload.pop("metadata_url", None)
    return DatasetIndex.model_validate(payload)


def _set_client_get(client: NEMARClient, responses_or_errors) -> MagicMock:
    """Wire a mock onto the client's internal httpx client.

    Returns the mock so the test can assert call counts. ``responses_or_errors``
    follows ``MagicMock.side_effect`` semantics.
    """
    mock_httpx = MagicMock()
    if isinstance(responses_or_errors, list):
        mock_httpx.get.side_effect = responses_or_errors
    else:
        mock_httpx.get.return_value = responses_or_errors
    # NEMARClient exposes its internal ``httpx.Client`` through a private
    # ``_client`` attribute so tests can substitute a mock without touching
    # the real network.
    client._client = mock_httpx
    return mock_httpx


class TestConstruction:
    def test_default_endpoint_url_is_data_nemar_org(self) -> None:
        client = NEMARClient()
        assert isinstance(client.endpoint, DataEndpoint)
        assert client.endpoint.url == "https://data.nemar.org/"

    def test_custom_data_url_is_normalized(self) -> None:
        client = NEMARClient(data_url="https://mirror.example.org")
        assert client.endpoint.url == "https://mirror.example.org/"

    def test_non_https_data_url_raises(self) -> None:
        with pytest.raises(ValueError, match="HTTPS"):
            NEMARClient(data_url="http://data.nemar.org/")

    def test_negative_max_retries_raises(self) -> None:
        with pytest.raises(ValueError, match="max_retries must be non-negative"):
            NEMARClient(max_retries=-1)

    def test_zero_max_retries_is_allowed(self) -> None:
        """``max_retries=0`` means "one attempt, no retries"."""
        client = NEMARClient(max_retries=0)
        assert client.max_retries == 0

    def test_metadata_timeout_default_matches_public_api(self) -> None:
        """The default metadata timeout matches the ``download()`` default."""
        client = NEMARClient()
        assert client.metadata_timeout == 30.0


class TestContextManager:
    def test_enter_returns_self(self) -> None:
        client = NEMARClient()
        with client as ctx:
            assert ctx is client

    def test_exit_closes_underlying_httpx_client(self) -> None:
        """``__exit__`` must release the owned ``httpx.Client``."""
        with mock.patch("nemar._client.httpx.Client") as fake_client_cls:
            fake_instance = MagicMock()
            fake_client_cls.return_value = fake_instance
            with NEMARClient() as client:
                # Constructing the client lazily owns one ``httpx.Client``.
                _ = client.endpoint  # touch to ensure no error on entry
            assert fake_instance.close.called

    def test_constructor_passes_timeout_and_headers_to_httpx(self) -> None:
        """The internal httpx.Client carries the user-agent and accept headers."""
        with mock.patch("nemar._client.httpx.Client") as fake_client_cls:
            fake_client_cls.return_value = MagicMock()
            with NEMARClient(metadata_timeout=12.5):
                pass
            # Inspect how httpx.Client was constructed.
            assert fake_client_cls.called
            kwargs = fake_client_cls.call_args.kwargs
            assert kwargs.get("follow_redirects") is True
            assert kwargs.get("timeout") == 12.5
            headers = kwargs.get("headers") or {}
            assert headers.get("accept") == "application/json"
            assert "nemar-py/" in headers.get("user-agent", "")


class TestFetchIndex:
    def test_validates_dataset_id_pattern(self) -> None:
        with NEMARClient() as client:
            with pytest.raises(ValueError, match="dataset must look like"):
                client.fetch_index("bad-id")

    def test_returns_dataset_index_with_matching_id(self) -> None:
        with NEMARClient() as client:
            _set_client_get(
                client,
                httpx.Response(
                    200,
                    json=make_index(dataset="nm000132"),
                    request=httpx.Request(
                        "GET", "https://data.nemar.org/nm000132/"
                    ),
                ),
            )
            index = client.fetch_index("nm000132")
        assert isinstance(index, DatasetIndex)
        assert index.dataset_id == "nm000132"

    def test_raises_when_payload_describes_other_dataset(self) -> None:
        with NEMARClient() as client:
            _set_client_get(
                client,
                httpx.Response(
                    200,
                    json=make_index(
                        dataset="nm000999",
                        metadata_url=None,
                        versions=[
                            {"version": "v1.0.0", "manifest_url": "/manifest.json"}
                        ],
                    ),
                    request=httpx.Request(
                        "GET", "https://data.nemar.org/nm000132/"
                    ),
                ),
            )
            with pytest.raises(RuntimeError, match="described nm000999"):
                client.fetch_index("nm000132")


class TestFetchMetadata:
    def test_returns_none_when_metadata_url_is_missing(self) -> None:
        """The index can advertise no metadata document."""
        with NEMARClient() as client:
            # No mock wiring needed -- the helper short-circuits before any GET.
            index = _make_index_obj(metadata_url=None)
            assert client.fetch_metadata(index) is None

    def test_returns_dict_when_metadata_url_is_advertised(self) -> None:
        with NEMARClient() as client:
            _set_client_get(
                client,
                httpx.Response(
                    200,
                    json={"Name": "nm000132", "BIDSVersion": "1.8.0"},
                    request=httpx.Request(
                        "GET", "https://data.nemar.org/nm000132/metadata.json"
                    ),
                ),
            )
            index = _make_index_obj()
            result = client.fetch_metadata(index)
        assert result == {"Name": "nm000132", "BIDSVersion": "1.8.0"}

    def test_raises_when_metadata_payload_is_not_an_object(self) -> None:
        with NEMARClient() as client:
            _set_client_get(
                client,
                httpx.Response(
                    200,
                    json=["not", "an", "object"],
                    request=httpx.Request(
                        "GET", "https://data.nemar.org/nm000132/metadata.json"
                    ),
                ),
            )
            index = _make_index_obj()
            with pytest.raises(RuntimeError, match="must be a JSON object"):
                client.fetch_metadata(index)


class TestFetchManifest:
    def test_returns_version_manifest(self) -> None:
        manifest_payload = [
            {
                "path": "dataset_description.json",
                "url": "https://data.nemar.org/nm000132/v1.0.0/dataset_description.json",
                "size": 2,
            }
        ]
        with NEMARClient() as client:
            _set_client_get(
                client,
                httpx.Response(
                    200,
                    json=manifest_payload,
                    request=httpx.Request(
                        "GET", "https://data.nemar.org/nm000132/v1.0.0/manifest.json"
                    ),
                ),
            )
            index = _make_index_obj()
            version = index.versions[0]
            manifest = client.fetch_manifest(index, version)
        assert isinstance(manifest, VersionManifest)
        assert len(manifest) == 1

    def test_translates_version_not_published_error(self) -> None:
        """A 404 with the magic "Version not published" body becomes a
        human-readable RuntimeError that explicitly mentions the data
        endpoint scope.
        """
        with NEMARClient() as client:
            _set_client_get(
                client,
                httpx.Response(
                    404,
                    json={"error": "Version not published"},
                    request=httpx.Request(
                        "GET", "https://data.nemar.org/nm000132/v1.0.0/manifest.json"
                    ),
                ),
            )
            index = _make_index_obj()
            version = index.versions[0]
            with pytest.raises(RuntimeError, match="not published on the data"):
                client.fetch_manifest(index, version)

    def test_resolves_manifest_url_through_endpoint(self) -> None:
        """The manifest URL is composed against the client's endpoint."""
        captured_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_urls.append(str(request.url))
            return httpx.Response(
                200,
                json=[
                    {
                        "path": "dataset_description.json",
                        "url": (
                            "https://data.nemar.org/nm000132/v1.0.0/"
                            "dataset_description.json"
                        ),
                        "size": 2,
                    }
                ],
                request=request,
            )

        transport = httpx.MockTransport(handler)
        with NEMARClient() as client:
            client._client = httpx.Client(transport=transport)
            index = _make_index_obj()
            version = index.versions[0]
            client.fetch_manifest(index, version)
        assert captured_urls == [
            "https://data.nemar.org/nm000132/v1.0.0/manifest.json"
        ]


_MANIFEST_URL = "https://data.nemar.org/nm000132/v1.0.0/manifest.json"
_GZ_URL = "https://data.nemar.org/nm000132/v1.0.0/files.json.gz"
_S3_GZ_URL = (
    "https://nemar.s3.us-east-2.amazonaws.com/nm000132/version/"
    "v1.0.0-files.json.gz?X-Amz-Expires=300&X-Amz-Signature=abc"
)
_FILES = [
    {
        "path": "dataset_description.json",
        "url": "https://data.nemar.org/nm000132/v1.0.0/dataset_description.json",
        "size": 2,
    },
    {
        "path": "sub-001/eeg/sub-001_task-x_eeg.edf",
        "url": "https://data.nemar.org/nm000132/v1.0.0/sub-001/eeg/sub-001_task-x_eeg.edf",
        "size": 10,
    },
]
# Shape of the live 413 body (nm000281 v1.0.5, trimmed).
_TOO_MANY_FILES = {
    "error": (
        "This version has more than 38000 files, which is more than "
        "manifest.json can list in one response."
    ),
    "dataset_id": "nm000132",
    "version": "v1.0.0",
    "limit": 38000,
    "full_manifest_url": _GZ_URL,
}


def _too_many_files_handler(captured_urls: list[str], s3_url: str = _S3_GZ_URL):
    """Mimic data.nemar.org: 413 on manifest.json, gz via a 302 to S3."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        captured_urls.append(url)
        if url.endswith("/manifest.json"):
            return httpx.Response(413, json=_TOO_MANY_FILES, request=request)
        if url.endswith("/files.json.gz"):
            return httpx.Response(302, headers={"location": s3_url}, request=request)
        # S3 serves the object with Content-Encoding: gzip, decoded by httpx.
        return httpx.Response(
            200,
            content=gzip.compress(json.dumps(_FILES).encode()),
            headers={"content-type": "application/json", "content-encoding": "gzip"},
            request=request,
        )

    return handler


def _fetch_manifest(handler, data_url: str = "https://data.nemar.org/"):
    with NEMARClient(data_url=data_url, max_retries=0) as client:
        client._client = httpx.Client(
            transport=httpx.MockTransport(handler), follow_redirects=True
        )
        index = _make_index_obj()
        return client.fetch_manifest(index, index.versions[0])


class TestFetchManifestTooManyFiles:
    """Manifests over the server's per-response file limit come as files.json.gz.

    For versions with more than 38,000 files ``manifest.json`` answers 413 and
    names ``files.json.gz`` (same fields, one gzipped JSON array), which
    data.nemar.org serves as a redirect to a presigned NEMAR S3 URL.
    """

    def test_413_falls_back_to_files_json_gz(self) -> None:
        captured_urls: list[str] = []
        manifest = _fetch_manifest(_too_many_files_handler(captured_urls))

        assert captured_urls == [_MANIFEST_URL, _GZ_URL, _S3_GZ_URL]
        assert [f.path for f in manifest] == [f["path"] for f in _FILES]
        assert [f.url for f in manifest] == [f["url"] for f in _FILES]
        assert manifest.manifest_url == _MANIFEST_URL

    def test_small_manifest_is_unchanged(self) -> None:
        """Below the limit only manifest.json is requested, parsed as before."""
        captured_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_urls.append(str(request.url))
            return httpx.Response(200, json=_FILES, request=request)

        manifest = _fetch_manifest(handler)

        assert captured_urls == [_MANIFEST_URL]
        assert [f.path for f in manifest] == [f["path"] for f in _FILES]

    def test_gz_redirect_off_nemar_origins_is_rejected(self) -> None:
        handler = _too_many_files_handler(
            [], s3_url="https://evil.example.com/stolen.json"
        )
        with pytest.raises(EndpointError, match="evil.example.com"):
            _fetch_manifest(handler)

    def test_off_origin_413_does_not_trigger_the_fallback(self) -> None:
        """manifest.json -> 302 -> evil 413 is refused before the fallback."""
        captured_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            captured_urls.append(url)
            if url == _MANIFEST_URL:
                return httpx.Response(
                    302,
                    headers={"location": "https://evil.example.com/manifest.json"},
                    request=request,
                )
            if url == "https://evil.example.com/manifest.json":
                return httpx.Response(413, json=_TOO_MANY_FILES, request=request)
            return httpx.Response(200, json=_FILES, request=request)

        with pytest.raises(EndpointError, match="evil.example.com"):
            _fetch_manifest(handler)
        assert captured_urls == [
            _MANIFEST_URL,
            "https://evil.example.com/manifest.json",
        ]

    def test_mirror_endpoint_does_not_trust_nemar_s3(self) -> None:
        """The S3 redirect is allowed only behind the default endpoint."""
        handler = _too_many_files_handler([])
        with pytest.raises(EndpointError, match="nemar.s3.us-east-2.amazonaws.com"):
            _fetch_manifest(handler, data_url="https://data.nemar.org:8443/")

    def test_default_endpoint_spelled_with_port_trusts_nemar_s3(self) -> None:
        manifest = _fetch_manifest(
            _too_many_files_handler([]), data_url="https://data.nemar.org:443/"
        )
        assert len(manifest) == len(_FILES)

    def test_mirror_serving_raw_gzip_on_its_origin(self) -> None:
        """A static files.json.gz without Content-Encoding is gunzipped."""

        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url).endswith("/manifest.json"):
                return httpx.Response(413, json=_TOO_MANY_FILES, request=request)
            return httpx.Response(
                200,
                content=gzip.compress(json.dumps(_FILES).encode()),
                headers={"content-type": "application/gzip"},
                request=request,
            )

        manifest = _fetch_manifest(handler, data_url="https://mirror.example.org/")
        assert [f.path for f in manifest] == [f["path"] for f in _FILES]

    def test_gz_failure_names_gz_and_the_413(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url).endswith("/manifest.json"):
                return httpx.Response(413, json=_TOO_MANY_FILES, request=request)
            return httpx.Response(404, json={"error": "gone"}, request=request)

        with pytest.raises(TransportError) as exc:
            _fetch_manifest(handler)
        message = str(exc.value)
        assert "via files.json.gz: HTTP 404" in message
        assert "manifest.json answered HTTP 413: too many files" in message
        assert exc.value.status_code == 404
        assert isinstance(exc.value.__cause__, TransportError)
        assert exc.value.__cause__.status_code == 404

    @pytest.mark.parametrize(
        ("status", "manifest_url"),
        [
            (403, "nm000132/v1.0.0/manifest.json"),
            (413, "nm000132/v1.0.0/listing.json"),
        ],
    )
    def test_no_fallback_without_413_on_manifest_json(
        self, status: int, manifest_url: str
    ) -> None:
        captured_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_urls.append(str(request.url))
            return httpx.Response(status, json={"error": "nope"}, request=request)

        with NEMARClient(max_retries=0) as client:
            client._client = httpx.Client(transport=httpx.MockTransport(handler))
            index = _make_index_obj(
                versions=[{"version": "v1.0.0", "manifest_url": manifest_url}]
            )
            with pytest.raises(TransportError, match=f"HTTP {status}"):
                client.fetch_manifest(index, index.versions[0])

        assert captured_urls == [f"https://data.nemar.org/{manifest_url}"]


class TestEndpointProperty:
    def test_endpoint_property_is_accessible(self) -> None:
        client = NEMARClient(data_url="https://mirror.example.org/")
        assert client.endpoint.url == "https://mirror.example.org/"


class TestRetriesPassedThrough:
    def test_fetch_index_retries_retryable_statuses(self) -> None:
        """The client uses its configured ``max_retries`` value."""
        # First call returns 503 (retryable), second returns the index.
        with NEMARClient(max_retries=1) as client:
            _set_client_get(
                client,
                [
                    httpx.Response(
                        503,
                        request=httpx.Request(
                            "GET", "https://data.nemar.org/nm000132/"
                        ),
                    ),
                    httpx.Response(
                        200,
                        json=make_index(dataset="nm000132"),
                        request=httpx.Request(
                            "GET", "https://data.nemar.org/nm000132/"
                        ),
                    ),
                ],
            )
            with mock.patch("nemar._transport.time.sleep"):
                index = client.fetch_index("nm000132")
        assert index.dataset_id == "nm000132"
