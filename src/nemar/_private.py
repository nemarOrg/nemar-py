"""Authenticated NEMAR data-host discovery and transfer (ADR 0114)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from nemar._backend import TransferBackend, TransferOptions
from nemar._constants import MULTIPART_THRESHOLD_BYTES
from nemar._models import DatasetFile, _hashes_from_annex_key, _validate_relative_path
from nemar._request import DownloadRequest
from nemar._retry import RetryPolicy
from nemar._staging import staged, staging_path
from nemar._streaming import PythonBackend
from nemar._verification import VerifyPolicy, git_blob_sha1
from nemar.errors import EndpointError, LocalTargetError, TransferError, TransportError

PRODUCTION_DATA_HOST = "https://private.nemar.org"
DEV_DATA_HOST = "https://private-test.nemar.org"
DEFAULT_API_URL = "https://api.nemar.org"

_DATA_HOST_BY_API: dict[str, str] = {
    "api.nemar.org": PRODUCTION_DATA_HOST,
    "nemar-api.sccn-org.workers.dev": PRODUCTION_DATA_HOST,
    "api-test.nemar.org": DEV_DATA_HOST,
    "nemar-api-dev.sccn-org.workers.dev": DEV_DATA_HOST,
}
_PRODUCTION_HOSTS = frozenset(
    {
        "api.nemar.org",
        "data.nemar.org",
        "zarr.nemar.org",
        "mcp.nemar.org",
        "derivatives.nemar.org",
        "private.nemar.org",
        "nemar-api.sccn-org.workers.dev",
        "api.osc.earth",
    }
)
_LEGACY_API_URLS = frozenset(
    {
        "https://api.osc.earth/nemar",
        "https://nemar-api.neuromechanist.workers.dev",
        "https://nemar-api-dev.shirazi-10f.workers.dev",
    }
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_ANNEX_KEY_RE = re.compile(
    r"^[A-Z0-9][A-Z0-9_]*-s(?P<size>\d{1,16})"
    r"(?:-S(?P<chunk>\d{1,16})-C\d{1,16})?--[A-Za-z0-9._-]+$"
)


class _OriginBearerAuth(httpx.Auth):
    """Attach ``Bearer`` auth strictly to *origin*; drop it on any redirect host."""

    def __init__(self, origin: str, token: str) -> None:
        u = httpx.URL(origin)
        self._origin = (u.scheme, u.netloc)
        self._value = f"Bearer {token}"

    def auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response, None]:
        if (request.url.scheme, request.url.netloc) == self._origin:
            request.headers["Authorization"] = self._value
        else:
            request.headers.pop("Authorization", None)
        yield request


def _account() -> dict:
    cfg_dir = os.environ.get("NEMAR_CONFIG_DIR")
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    cfg = (Path(cfg_dir) if cfg_dir else base / "nemar") / "config.json"
    if not cfg_dir and not cfg.exists():
        cfg = Path.home() / ".nemar" / "config.json"
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if "accounts" not in data:
        return data
    accounts, active = data["accounts"], data.get("activeAccount")
    if isinstance(accounts, dict) and isinstance(active, str):
        account = accounts.get(active)
        if isinstance(account, dict):
            return account
    return {}


def resolve_credentials() -> tuple[str | None, str]:
    """Resolve credentials from the environment or the active CLI account."""
    account = _account()
    key = (
        os.getenv("NEMAR_API_KEY", "").strip()
        or account.get("apiKey")
        or account.get("api_key")
    )
    key = key.strip() if isinstance(key, str) else None
    if key and not all("!" <= c <= "~" for c in key):
        raise EndpointError("Invalid characters in NEMAR API key.")
    url = os.getenv("NEMAR_API_URL") or account.get("apiUrl")
    url = url.strip().rstrip("/") if isinstance(url, str) else ""
    return key or None, DEFAULT_API_URL if not url or url in _LEGACY_API_URLS else url


def data_host_for_api(api_url: str) -> str | None:
    """Return the default data host paired with this API."""
    origin = _vet_origin(api_url)
    if not origin or not origin.startswith("https://"):
        return None
    return _DATA_HOST_BY_API.get(origin.removeprefix("https://"))


def _vet_origin(raw: str) -> str | None:
    text = raw.strip()
    if any(c in "?#@%\\" or not "!" <= c <= "~" for c in text):
        return None
    try:
        p = urlsplit(text)
        port = p.port
    except ValueError:
        return None
    host = (p.hostname or "").lower().rstrip(".")
    if not host or port == 0 or p.path not in ("", "/"):
        return None
    if p.scheme != "https" and not (p.scheme == "http" and host in _LOOPBACK_HOSTS):
        return None
    host_fmt = f"[{host}]" if ":" in host else host
    default_port = 443 if p.scheme == "https" else 80
    suffix = f":{port}" if port and port != default_port else ""
    return f"{p.scheme}://{host_fmt}{suffix}"


def allowed_data_hosts(api_url: str = DEFAULT_API_URL) -> tuple[str, ...]:
    """Return ADR-0114 vetted origins to which ``NEMAR_API_KEY`` may be sent."""
    only = os.environ.get("NEMAR_DATA_HOSTS_ONLY", "") == "1"
    derived = data_host_for_api(api_url)
    prod_api = derived == PRODUCTION_DATA_HOST
    hosts: list[str] = [] if (only or derived is None) else [derived]
    for item in os.environ.get("NEMAR_DATA_HOSTS", "").split(","):
        if not item.strip():
            continue
        origin = _vet_origin(item)
        if origin is None or (
            not prod_api and urlsplit(origin).hostname in _PRODUCTION_HOSTS
        ):
            raise EndpointError("Invalid or disallowed NEMAR_DATA_HOSTS origin.")
        if origin not in hosts:
            hosts.append(origin)
    return tuple(hosts)


def check_private_target(
    root: Path, files: Sequence[DatasetFile], selected: Sequence[DatasetFile]
) -> None:
    """Check identity and paths before even size-only resume checks."""
    if (root / ".git").exists():
        raise LocalTargetError(f"Target directory {root} is a git repository.")
    # Private descriptions need not have a DOI or version. Compare the Git blob.
    description = root / "dataset_description.json"
    if description.exists():
        oid = next((f.git_sha1 for f in files if f.path == description.name), None)
        if (
            description.is_symlink()
            or not description.is_file()
            or not oid
            or git_blob_sha1(description) != oid
        ):
            raise LocalTargetError("Local dataset_description.json differs from Git.")
    for file in selected:
        dst = root / file.path
        if dst.resolve() != dst or staging_path(dst).is_symlink():
            raise LocalTargetError(f"Refusing to traverse symlink at {file.path!r}.")


def _git(
    bare: Path,
    *args: str,
    auth: dict[str, str] | None = None,
    stdin: bytes | None = None,
    timeout: int = 120,
) -> bytes:
    # Isolate every Git command from user config and inherited GIT_DIR overrides.
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(bare.parent),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        **(auth or {}),
    }
    try:
        return subprocess.run(
            ["git", *args],
            cwd=bare,
            env=env,
            input=stdin,
            capture_output=True,
            timeout=timeout,
            check=True,
        ).stdout
    except FileNotFoundError as exc:
        raise TransferError(
            "Authenticated NEMAR downloads require Git on PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise TransferError(f"Git timed out after {timeout} seconds.") from exc
    except subprocess.CalledProcessError as exc:
        raise TransferError(
            f"Git failed for {bare.name} (exit {exc.returncode})."
        ) from exc


def _read_git_blobs(bare_dir: Path, oids: list[str]) -> dict[str, bytes]:
    if not oids:
        return {}
    unique = dict.fromkeys(oids)
    raw = _git(
        bare_dir,
        "cat-file",
        "--batch",
        stdin="".join(f"{o}\n" for o in unique).encode("ascii"),
    )
    stream = io.BytesIO(raw)
    out = {}
    for oid in unique:
        header = stream.readline().split()
        if len(header) != 3 or header[:2] != [oid.encode(), b"blob"]:
            raise TransferError(f"Missing Git blob {oid}.")
        out[oid] = stream.read(int(header[2]))
        if stream.read(1) != b"\n":
            raise TransferError(f"Incomplete Git blob {oid}.")
    return out


class _DataHostBackend:
    """``TransferBackend`` reading git blobs locally and annex objects via HTTPS."""

    def __init__(self, *, bare_dir: Path, origin: str, key: str) -> None:
        self._bare_dir = bare_dir
        self._https = PythonBackend(auth=_OriginBearerAuth(origin, key))

    def transfer(
        self,
        files: Sequence[DatasetFile],
        *,
        target_dir: Path,
        options: TransferOptions,
        verify: VerifyPolicy,
        retry: RetryPolicy,
    ) -> None:
        # Bound batch memory to the larger of one file or the multipart threshold.
        batch: list[tuple[str, str]] = []
        size = 0
        annex_files = []
        for file in files:
            if file.git_sha1 is None:
                annex_files.append(file)
                continue
            if size + (file.size or 0) > MULTIPART_THRESHOLD_BYTES:
                self._write_blobs(batch, target_dir)
                batch.clear()
                size = 0
            batch.append((file.path, file.git_sha1))
            size += file.size or 0
        self._write_blobs(batch, target_dir)
        if annex_files:
            self._https.transfer(
                annex_files,
                target_dir=target_dir,
                options=options,
                verify=verify,
                retry=retry,
            )

    def _write_blobs(self, batch: list[tuple[str, str]], target_dir: Path) -> None:
        blobs = _read_git_blobs(self._bare_dir, [oid for _, oid in batch])
        for path, oid in batch:
            with staged(target_dir / path) as tmp:
                tmp.write_bytes(blobs[oid])


def _clone(origin: str, key: str, bare: Path, request: DownloadRequest) -> None:
    tag = request.requested_tag
    if tag == "latest":
        tag = None
    if tag is not None and (".." in tag or not _SAFE_TAG_RE.fullmatch(tag)):
        raise ValueError(f"Invalid version tag {tag!r}.")

    basic = base64.b64encode(f"nemar:{key}".encode()).decode("ascii")
    _git(
        bare,
        "-c",
        "http.followRedirects=false",
        "-c",
        f"core.hooksPath={os.devnull}",
        "-c",
        "protocol.file.allow=never",
        "clone",
        "--bare",
        "--depth=1",
        *([f"--branch={tag}"] if tag else []),
        "--",
        f"{origin}/git/{request.dataset}.git",
        ".",
        auth={
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"http.{origin}/.extraHeader",
            "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}",
        },
        timeout=300,
    )


def _list_files(bare: Path, origin: str, dataset: str) -> list[DatasetFile]:
    tree = _git(bare, "ls-tree", "-rlz", "HEAD", timeout=60)
    files: list[DatasetFile] = []
    links: list[tuple[str, str]] = []
    for item in tree.split(b"\0"):
        if not item:
            continue
        header, _, path = item.partition(b"\t")
        rel = _validate_relative_path(path.decode("utf-8"))
        if "\\" in rel or rel.split("/", 1)[0].lower() in {".git", ".datalad"}:
            continue
        mode, kind, oid, size = header.decode("ascii").split()
        if kind != "blob":
            continue
        if mode == "120000" and int(size) <= 4096:
            links.append((rel, oid))
        elif mode in {"100644", "100755"}:
            files.append(DatasetFile(rel, f"git://{oid}", int(size), git_sha1=oid))

    targets = _read_git_blobs(bare, [oid for _, oid in links])
    for rel, oid in links:
        target = targets[oid]
        if b".git/annex/objects/" not in target:
            continue
        key = target.rsplit(b"/", 1)[-1].decode("ascii", errors="replace")
        match = _ANNEX_KEY_RE.fullmatch(key) if len(key) <= 255 else None
        if match is None:
            raise TransferError(f"Malformed git-annex key in {rel!r}.")
        chunk = match["chunk"]
        sha256, md5 = (None, None) if chunk else _hashes_from_annex_key(key)
        files.append(
            DatasetFile(
                path=rel,
                url=f"{origin}/o/{dataset}/{key}",
                size=None if chunk else int(match["size"]),
                sha256=sha256,
                md5=md5,
            )
        )
    return files


def _find_host(request: DownloadRequest, key: str, hosts: Sequence[str]) -> str:
    error = TransportError(
        f"HTTP 404: {request.dataset} was not found on configured NEMAR data hosts.",
        status_code=404,
    )
    with httpx.Client(
        timeout=request.metadata_timeout, follow_redirects=False
    ) as client:
        for origin in hosts:
            try:
                resp = client.get(
                    f"{origin}/api/datasets/{request.dataset}",
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Accept": "application/json",
                    },
                )
                if resp.status_code == 404:
                    continue
                if resp.status_code != 200:
                    error = TransportError(
                        f"HTTP {resp.status_code} looking up {request.dataset} "
                        f"on {origin}.",
                        status_code=resp.status_code,
                    )
                    continue
                match resp.json():
                    case {"dataset": {"id": dataset}} if dataset == request.dataset:
                        return origin
                error = TransportError(f"Unexpected dataset response from {origin}.")
            except (httpx.HTTPError, ValueError) as exc:
                error = TransportError(
                    f"Lookup failed on {origin} ({type(exc).__name__})."
                )
    raise error


@contextmanager
def open_data_host_source(
    request: DownloadRequest,
) -> Iterator[tuple[list[DatasetFile], TransferBackend]]:
    """Yield files and a backend while the temporary bare clone exists."""
    key, api_url = resolve_credentials()
    if not key:
        raise TransportError(
            f"HTTP 404: {request.dataset} unavailable. For private datasets, "
            "set NEMAR_API_KEY or run nemar auth login.",
            status_code=404,
        )
    origin = _find_host(request, key, allowed_data_hosts(api_url))
    with tempfile.TemporaryDirectory(prefix="nemar_dh_") as tmp:
        bare = Path(tmp) / f"{request.dataset}.git"
        bare.mkdir()
        _clone(origin, key, bare, request)
        yield (
            _list_files(bare, origin, request.dataset),
            _DataHostBackend(bare_dir=bare, origin=origin, key=key),
        )
