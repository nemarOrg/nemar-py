"""Compact end-to-end & security tests for ADR-0114 data-host downloads."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import subprocess
import threading
from pathlib import Path

import pytest

import nemar
from nemar._private import allowed_data_hosts, data_host_for_api, resolve_credentials
from nemar.errors import (
    EndpointError,
    LocalTargetError,
    TransferError,
    TransportError,
    VerificationError,
)


def _make_smart_http_annex_repo(
    root: Path, dataset_id: str, edf_bytes: bytes
) -> tuple[Path, str]:
    work = root / "src_work"
    work.mkdir()
    subprocess.run(["git", "init", str(work)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(work), "config", "user.email", "t@t.org"], check=True
    )
    subprocess.run(["git", "-C", str(work), "config", "user.name", "Test"], check=True)
    (work / "dataset_description.json").write_text(
        json.dumps({"Name": "Private EEG", "BIDSVersion": "1.8.0"}), encoding="utf-8"
    )
    eeg = work / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    (eeg / "sub-01_task-rest_events.tsv").write_text(
        "onset\tduration\ttrial_type\n1.0\t2.0\trest\n", encoding="utf-8"
    )
    # Non-annex symlink pointing outside repo — must never be dereferenced
    (work / "OUTSIDE_SYMLINK").symlink_to("/etc/passwd")

    sha = hashlib.sha256(edf_bytes).hexdigest()
    key = f"SHA256E-s{len(edf_bytes)}--{sha}.edf"
    (eeg / "sub-01_task-rest_eeg.edf").symlink_to(
        f"../../.git/annex/objects/aa/bb/{key}/{key}"
    )
    subprocess.run(["git", "-C", str(work), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(work), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )

    git_root = root / "git"
    git_root.mkdir()
    bare = git_root / f"{dataset_id}.git"
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(bare), "config", "http.receivepack", "false"], check=True
    )
    return git_root, key


def test_credentials_and_origin_fences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEMAR_API_KEY", raising=False)
    monkeypatch.delenv("NEMAR_API_URL", raising=False)
    monkeypatch.delenv("NEMAR_DATA_HOSTS", raising=False)
    monkeypatch.delenv("NEMAR_DATA_HOSTS_ONLY", raising=False)

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    monkeypatch.setenv("NEMAR_CONFIG_DIR", str(cfg_dir))
    assert resolve_credentials() == (None, "https://api.nemar.org")

    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "activeAccount": "lab",
                "accounts": {
                    "lab": {
                        "apiKey": "nmr_acct_key_123",
                        "apiUrl": "https://api-test.nemar.org",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert resolve_credentials() == ("nmr_acct_key_123", "https://api-test.nemar.org")
    assert data_host_for_api("https://api-test.nemar.org") == (
        "https://private-test.nemar.org"
    )
    assert data_host_for_api("http://api.nemar.org") is None
    assert allowed_data_hosts("https://api-test.nemar.org") == (
        "https://private-test.nemar.org",
    )

    # Legacy API URL migration + flat config fallback
    (cfg_dir / "config.json").write_text(
        json.dumps({"apiKey": "nmr_flat", "apiUrl": "https://api.osc.earth/nemar"}),
        encoding="utf-8",
    )
    assert resolve_credentials() == ("nmr_flat", "https://api.nemar.org")

    # Non-production API must refuse production hosts in NEMAR_DATA_HOSTS
    for bad in (
        "https://private.nemar.org",
        "http://cleartext.example.com",
        "https://user:pw@host.org",
        "https://host.org/subpath",
    ):
        monkeypatch.setenv("NEMAR_DATA_HOSTS", bad)
        with pytest.raises(EndpointError):
            allowed_data_hosts("https://api-test.nemar.org")

    monkeypatch.setenv("NEMAR_API_KEY", "bad\nkey")
    with pytest.raises(EndpointError):
        resolve_credentials()


def test_smart_http_data_host_download_redirect_auth_strip_and_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_id = "np000001"
    secret = "nmr_private_secret_0123456789"
    expected_basic = "Basic " + base64.b64encode(f"nemar:{secret}".encode()).decode()
    edf_bytes = b"EDF_SIGNAL_FRAME_" * 64
    git_root, annex_key = _make_smart_http_annex_repo(tmp_path, dataset_id, edf_bytes)
    git_backend = str(
        Path(subprocess.check_output(["git", "--exec-path"], text=True).strip())
        / "git-http-backend"
    )

    presigned_auth: list[str | None] = []
    git_auth: list[str] = []
    corrupt = {"on": False}

    class _Storage(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            presigned_auth.append(self.headers.get("Authorization"))
            body = (b"BAD!" + edf_bytes[4:]) if corrupt["on"] else edf_bytes
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a: object) -> None:
            return

    storage_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Storage)
    storage_port = storage_srv.server_address[1]
    threading.Thread(target=storage_srv.serve_forever, daemon=True).start()

    class _DataHost(http.server.BaseHTTPRequestHandler):
        def _handle_git(self, method: str) -> None:
            auth = self.headers.get("Authorization", "")
            if auth != expected_basic:
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="nemar"')
                self.end_headers()
                return
            git_auth.append(auth)
            path_part, _, query = self.path.partition("?")
            n_body = int(self.headers.get("Content-Length") or 0)
            req_body = self.rfile.read(n_body) if n_body else b""
            cgi_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "GIT_PROJECT_ROOT": str(git_root),
                "GIT_HTTP_EXPORT_ALL": "1",
                "PATH_INFO": path_part.removeprefix("/git"),
                "QUERY_STRING": query,
                "REQUEST_METHOD": method,
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(len(req_body)),
                "REMOTE_USER": "nemar",
            }
            proc = subprocess.run(
                [git_backend],
                input=req_body,
                env=cgi_env,
                capture_output=True,
                check=True,
            )
            hdr_blob, _, out_body = proc.stdout.partition(b"\r\n\r\n")
            if not out_body and b"\n\n" in proc.stdout:
                hdr_blob, _, out_body = proc.stdout.partition(b"\n\n")
            status = 200
            hdrs: list[tuple[str, str]] = []
            for line in hdr_blob.decode("latin1").splitlines():
                k, _, v = line.partition(":")
                if k.lower() == "status":
                    status = int(v.strip().split()[0])
                elif k:
                    hdrs.append((k.strip(), v.strip()))
            self.send_response(status)
            for k, v in hdrs:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(out_body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/git/"):
                self._handle_git("GET")
                return
            if self.path == f"/api/datasets/{dataset_id}":
                if self.headers.get("Authorization") != f"Bearer {secret}":
                    self.send_response(401)
                    self.end_headers()
                    return
                body = json.dumps({"dataset": {"id": dataset_id}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == f"/o/{dataset_id}/{annex_key}":
                if self.headers.get("Authorization") != f"Bearer {secret}":
                    self.send_response(401)
                    self.end_headers()
                    return
                self.send_response(302)
                self.send_header(
                    "Location", f"http://localhost:{storage_port}/signed/{annex_key}"
                )
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path.startswith("/git/"):
                self._handle_git("POST")
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *_a: object) -> None:
            return

    host_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DataHost)
    host_port = host_srv.server_address[1]
    threading.Thread(target=host_srv.serve_forever, daemon=True).start()

    try:
        origin = f"http://127.0.0.1:{host_port}"
        monkeypatch.setenv("NEMAR_DATA_HOSTS", origin)
        monkeypatch.setenv("NEMAR_DATA_HOSTS_ONLY", "1")

        # 1. No key -> 404 TransportError; wrong key -> 401 TransportError
        monkeypatch.delenv("NEMAR_API_KEY", raising=False)
        monkeypatch.setenv("NEMAR_CONFIG_DIR", str(tmp_path / "empty_cfg"))
        with pytest.raises(TransportError) as e404:
            nemar.download(dataset=dataset_id, target_dir=tmp_path / "nokey")
        assert e404.value.status_code == 404

        monkeypatch.setenv("NEMAR_API_KEY", "nmr_wrong")
        with pytest.raises(TransportError) as e401:
            nemar.download(dataset=dataset_id, target_dir=tmp_path / "badkey")
        assert e401.value.status_code == 401

        # 2. Valid key: smart-HTTP bare clone + PythonBackend redirect auth-stripping
        monkeypatch.setenv("NEMAR_API_KEY", secret)
        out = tmp_path / "hydrated"
        nemar.download(dataset=dataset_id, target_dir=out)

        edf = out / "sub-01" / "eeg" / "sub-01_task-rest_eeg.edf"
        assert edf.is_file() and not edf.is_symlink() and edf.read_bytes() == edf_bytes
        assert not (out / ".git").exists()
        assert not (out / "OUTSIDE_SYMLINK").exists()
        assert git_auth and all(a == expected_basic for a in git_auth)
        assert presigned_auth == [None]

        # 3. trust_existing=True re-run & metadata-only no_data=True
        nemar.download(dataset=dataset_id, target_dir=out, trust_existing=True)
        assert len(presigned_auth) == 1
        nodata_out = tmp_path / "nodata"
        nemar.download(dataset=dataset_id, target_dir=nodata_out, no_data=True)
        assert (nodata_out / "dataset_description.json").is_file()
        assert not (nodata_out / "sub-01" / "eeg" / "sub-01_task-rest_eeg.edf").exists()

        # 4. Target .git guard, unsafe tag guard, and corrupted-byte VerificationError
        git_dir = tmp_path / "git_clash"
        (git_dir / ".git").mkdir(parents=True)
        with pytest.raises(LocalTargetError):
            nemar.download(dataset=dataset_id, target_dir=git_dir)
        with pytest.raises(ValueError, match="Invalid version tag"):
            nemar.download(
                dataset=dataset_id,
                target_dir=tmp_path / "bad_tag",
                tag="--upload-pack=evil",
            )

        corrupt["on"] = True
        with pytest.raises((TransferError, VerificationError)):
            nemar.download(
                dataset=dataset_id,
                target_dir=tmp_path / "corrupt",
                max_retries=0,
            )
    finally:
        host_srv.shutdown()
        storage_srv.shutdown()
