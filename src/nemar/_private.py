"""Authenticated NEMAR data-host source & transfer adapter (ADR 0114).

Resolves datasets hosted on authenticated NEMAR data hosts
(``https://private.nemar.org`` or ``NEMAR_DATA_HOSTS``) into ``DatasetFile``
entries plus a :class:`~nemar._backend.TransferBackend`, handing selection,
collision checks, pending partitioning, and hash verification back to
:mod:`nemar._download`.

Deliberate simplifications:
- Credentials resolve from ``NEMAR_API_KEY`` or ``nemar auth login``'s
  ``config.json`` (no extra ``api_key`` kwarg on :func:`nemar.download`).
- Pre-ADR-0114 unpublished S3-STS drafts on ``api.nemar.org`` are omitted; add
  an STS :class:`~nemar.s3.S3Backend` path only if pre-publication drafts ever
  need Python downloads outside ``private.nemar.org``.
"""

from __future__ import annotations

import base64
import json
import os
import posixpath
import re
import subprocess
import tempfile
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote, urlparse

import httpx

from nemar._backend import TransferBackend, TransferOptions
from nemar._models import DatasetFile, _hashes_from_annex_key, _validate_relative_path
from nemar._request import DownloadRequest
from nemar._retry import RetryPolicy
from nemar._staging import staged
from nemar._streaming import PythonBackend
from nemar._verification import VerifyPolicy
from nemar.errors import EndpointError, TransferError, TransportError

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


def resolve_credentials() -> tuple[str | None, str]:
    """Resolve ``(api_key, api_url)`` from env or ``nemar`` CLI ``config.json``."""
    cfg_key: str | None = None
    cfg_url: str | None = None
    cfg_dir = os.environ.get("NEMAR_CONFIG_DIR", "").strip()
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    base = Path(cfg_dir) if cfg_dir else (xdg / "nemar")
    for cfg in (base / "config.json", Path.home() / ".nemar" / "config.json"):
        if not cfg.is_file():
            continue
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        accts, active = data.get("accounts"), data.get("activeAccount")
        acct = (
            accts.get(active)
            if isinstance(accts, dict) and isinstance(active, str)
            else None
        )
        src = acct if isinstance(acct, dict) else data
        k, u = src.get("apiKey") or data.get("api_key"), src.get("apiUrl")
        cfg_key = k.strip() if isinstance(k, str) and k.strip() else None
        cfg_url = u.strip() if isinstance(u, str) and u.strip() else None
        if cfg_key:
            break

    env_k = os.environ.get("NEMAR_API_KEY", "").strip()
    key = env_k or cfg_key
    if key and any(c in key for c in "\r\n\x00"):
        raise EndpointError("Invalid control characters in NEMAR API key.")
    raw_url = (os.environ.get("NEMAR_API_URL") or cfg_url or "").strip().rstrip("/")
    api_url = (
        DEFAULT_API_URL if (not raw_url or raw_url in _LEGACY_API_URLS) else raw_url
    )
    return key, api_url


def data_host_for_api(api_url: str) -> str | None:
    """Return the default ADR-0114 data host paired with *api_url*, or ``None``."""
    p = urlparse(api_url.strip())
    if p.scheme != "https" or p.username or p.password or p.port:
        return None
    return _DATA_HOST_BY_API.get((p.hostname or "").lower().rstrip("."))


def _vet_origin(raw: str) -> str | None:
    text = raw.strip()
    if not text or any(c in text for c in "?#@\r\n\x00"):
        return None
    try:
        p = urlparse(text)
        port = p.port
    except ValueError:
        return None
    host = (p.hostname or "").lower().rstrip(".")
    if not host or p.username or p.password or p.path not in ("", "/"):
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
            not prod_api
            and (urlparse(origin).hostname or "").lower().rstrip(".")
            in _PRODUCTION_HOSTS
        ):
            raise EndpointError(f"Invalid NEMAR_DATA_HOSTS origin: {item!r}")
        if origin not in hosts:
            hosts.append(origin)
    return tuple(hosts)


def _read_git_blobs(bare_dir: Path, oids: list[str]) -> dict[str, bytes]:
    if not oids:
        return {}
    unique = list(dict.fromkeys(oids))
    proc = subprocess.run(
        ["git", "-C", str(bare_dir), "cat-file", "--batch"],
        input=("".join(f"{o}\n" for o in unique)).encode("ascii"),
        capture_output=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise TransferError("Failed to read git objects from data-host clone.")
    out: dict[str, bytes] = {}
    raw, pos = proc.stdout, 0
    while pos < len(raw):
        nl = raw.index(b"\n", pos)
        oid, _kind, size_s = raw[pos:nl].decode("ascii").split()
        end = nl + 1 + int(size_s)
        out[oid] = raw[nl + 1 : end]
        pos = end + 1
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
        root = target_dir.resolve()
        for f in files:
            dst = target_dir / f.path
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink() or not dst.parent.resolve().is_relative_to(root):
                raise TransferError(f"Refusing to traverse symlink at {f.path!r}.")

        git_files = [f for f in files if f.git_sha1 is not None]
        annex_files = [f for f in files if f.git_sha1 is None]
        blobs = _read_git_blobs(
            self._bare_dir, [f.git_sha1 for f in git_files if f.git_sha1]
        )
        for f in git_files:
            assert f.git_sha1 is not None
            with staged(target_dir / f.path) as tmp_p:
                Path(tmp_p).write_bytes(blobs[f.git_sha1])
        if annex_files:
            self._https.transfer(
                annex_files,
                target_dir=target_dir,
                options=options,
                verify=verify,
                retry=retry,
            )


def _bare_clone_and_list(
    origin: str, key: str, bare: Path, tmp_home: str, request: DownloadRequest
) -> list[DatasetFile]:
    tag = request.requested_tag
    if tag is not None and (".." in tag or not _SAFE_TAG_RE.fullmatch(tag)):
        raise ValueError(f"Invalid version tag {tag!r}.")

    basic = base64.b64encode(f"nemar:{key}".encode()).decode("ascii")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tmp_home,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_COUNT": "4",
        "GIT_CONFIG_KEY_0": "http.followRedirects",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "core.hooksPath",
        "GIT_CONFIG_VALUE_1": "/dev/null",
        "GIT_CONFIG_KEY_2": "protocol.file.allow",
        "GIT_CONFIG_VALUE_2": "never",
        "GIT_CONFIG_KEY_3": f"http.{origin}/.extraHeader",
        "GIT_CONFIG_VALUE_3": f"Authorization: Basic {basic}",
    }
    branch = [f"--branch={tag}"] if tag else []
    clone = subprocess.run(
        [
            "git",
            "clone",
            "--bare",
            "--depth",
            "1",
            "--single-branch",
            "--no-recurse-submodules",
            *branch,
            "--",
            f"{origin}/git/{request.dataset}.git",
            str(bare),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if clone.returncode != 0:
        raise TransferError(
            f"git clone failed from {origin} (exit {clone.returncode})."
        )

    ls = subprocess.run(
        ["git", "-C", str(bare), "ls-tree", "-r", "-l", "-z", "HEAD"],
        capture_output=True,
        timeout=60,
        check=False,
    )
    if ls.returncode != 0:
        raise TransferError("Failed to list files in data-host repository.")

    entries: list[tuple[str, str, int, str]] = []
    sym_oids: list[str] = []
    for item in ls.stdout.split(b"\x00"):
        if not item:
            continue
        hdr, _, path_b = item.partition(b"\t")
        rel = _validate_relative_path(path_b.decode("utf-8", errors="replace"))
        if "\\" in rel or rel.split("/", 1)[0] in {".git", ".datalad"}:
            continue
        mode, kind, oid, sz = hdr.decode("ascii").split()
        if kind == "blob" and mode == "120000":
            sym_oids.append(oid)
            entries.append((mode, oid, 0, rel))
        elif kind == "blob" and mode in {"100644", "100755"}:
            entries.append((mode, oid, int(sz), rel))

    sym_map = _read_git_blobs(bare, sym_oids)
    all_files: list[DatasetFile] = []
    for mode, oid, sz, rel in entries:
        if mode == "120000":
            target = sym_map[oid].decode("utf-8", errors="replace").strip()
            if ".git/annex/objects/" not in target:
                continue
            annex_key = posixpath.basename(target)
            m = _ANNEX_KEY_RE.fullmatch(annex_key) if len(annex_key) <= 255 else None
            if m is None:
                raise TransferError(f"Malformed git-annex key in {rel!r}.")
            sha256, md5 = (
                (None, None) if m["chunk"] else _hashes_from_annex_key(annex_key)
            )
            obj_url = (
                f"{origin}/o/{quote(request.dataset, safe='')}/"
                f"{quote(annex_key, safe='')}"
            )
            all_files.append(
                DatasetFile(
                    path=rel,
                    url=obj_url,
                    size=None if m["chunk"] else int(m["size"]),
                    sha256=sha256,
                    md5=md5,
                )
            )
        else:
            all_files.append(
                DatasetFile(path=rel, url=f"git://{oid}", size=sz, git_sha1=oid)
            )
    return all_files


@contextmanager
def open_data_host_source(
    request: DownloadRequest,
) -> Iterator[tuple[list[DatasetFile], TransferBackend] | None]:
    """Yield ``(files, backend)`` from the first authorized ADR-0114 data host."""
    key, api_url = resolve_credentials()
    hosts = allowed_data_hosts(api_url) if key else ()
    if not key or not hosts:
        yield None
        return

    refused: list[str] = []
    found_origin: str | None = None
    with httpx.Client(
        timeout=request.metadata_timeout, follow_redirects=False
    ) as client:
        for origin in hosts:
            try:
                resp = client.get(
                    f"{origin}/api/datasets/{quote(request.dataset, safe='')}",
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Accept": "application/json",
                    },
                )
            except httpx.HTTPError:
                continue
            if resp.status_code == 401:
                refused.append(origin)
            elif resp.status_code == 200:
                try:
                    ds = (resp.json() or {}).get("dataset") or {}
                except ValueError:
                    continue
                if isinstance(ds, dict) and ds.get("id") == request.dataset:
                    found_origin = origin
                    break

    if found_origin is None:
        if refused:
            raise TransportError(
                f"NEMAR API key refused by {', '.join(refused)}.", status_code=401
            )
        yield None
        return

    with tempfile.TemporaryDirectory(prefix="nemar_dh_") as tmp:
        bare = Path(tmp) / f"{request.dataset}.git"
        files = _bare_clone_and_list(found_origin, key, bare, tmp, request)
        yield files, _DataHostBackend(bare_dir=bare, origin=found_origin, key=key)
