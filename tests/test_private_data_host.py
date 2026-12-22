"""Compact end-to-end & security tests for ADR-0114 data-host downloads."""

from __future__ import annotations

import base64
import email
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from pytest_httpserver import HTTPServer
from werkzeug.wrappers import Request, Response

import nemar
from nemar._private import allowed_data_hosts, data_host_for_api, resolve_credentials
from nemar.errors import (
    EndpointError,
    LocalTargetError,
    TransferError,
    TransportError,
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
    monkeypatch.setenv("HOME", str(tmp_path))
    legacy = tmp_path / ".nemar"
    legacy.mkdir()
    (legacy / "config.json").write_text('{"apiKey":"other-account"}')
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


def test_only_missing_public_index_triggers_private_lookup(tmp_path):
    missing = TransportError("HTTP 404", status_code=404)
    with (
        patch("nemar._download.NEMARClient") as client,
        patch("nemar._private.resolve_credentials", return_value=(None, "")) as auth,
    ):
        public = client.return_value.__enter__.return_value
        public.fetch_manifest.side_effect = missing
        with pytest.raises(TransportError, match="HTTP 404"):
            nemar.download(dataset="nm000001", target_dir=tmp_path)
        public.fetch_index.side_effect = missing
        with pytest.raises(TransportError, match="HTTP 404"):
            nemar.download(dataset="nm000001", data_url="https://mirror.example.org")
        auth.assert_not_called()
        with pytest.raises(TransportError) as exc:
            nemar.download(dataset="nm000001", target_dir=tmp_path)
        assert exc.value.status_code == 404
        auth.assert_called_once()


@pytest.mark.parametrize(
    "response, status",
    [
        (httpx.Response(503), 503),
        (httpx.Response(200, json=["bad"]), None),
        (httpx.ConnectTimeout("timeout"), None),
    ],
)
def test_lookup_errors_are_not_missing_datasets(
    monkeypatch, tmp_path, response, status
):
    monkeypatch.setenv("NEMAR_API_KEY", "test")
    monkeypatch.setenv("NEMAR_DATA_HOSTS_ONLY", "1")
    monkeypatch.setenv("NEMAR_DATA_HOSTS", "https://host.example.org")
    with patch.object(httpx.Client, "get", side_effect=[response]):
        with pytest.raises(TransportError) as exc:
            nemar.download(dataset="np000001", target_dir=tmp_path)
    assert exc.value.status_code == status


def test_smart_http_data_host_download_redirect_auth_strip_and_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, httpserver: HTTPServer
) -> None:
    dataset_id = "np000001"
    secret = "nmr_private_secret_0123456789"
    expected_basic = "Basic " + base64.b64encode(f"nemar:{secret}".encode()).decode()
    edf_bytes = b"EDF_SIGNAL_FRAME_" * 64
    git_root, annex_key = _make_smart_http_annex_repo(tmp_path, dataset_id, edf_bytes)

    def serve_git(request: Request) -> Response:
        body = request.get_data()
        result = subprocess.run(
            ["git", "http-backend"],
            input=body,
            env={
                "PATH": os.environ.get("PATH", os.defpath),
                "GIT_PROJECT_ROOT": str(git_root),
                "GIT_HTTP_EXPORT_ALL": "1",
                "PATH_INFO": request.path.removeprefix("/git"),
                "QUERY_STRING": request.query_string.decode(),
                "REQUEST_METHOD": request.method,
                "CONTENT_TYPE": request.content_type or "",
                "CONTENT_LENGTH": str(len(body)),
                "REMOTE_USER": "nemar",
            },
            capture_output=True,
            check=True,
        )
        headers, _, data = result.stdout.partition(b"\r\n\r\n")
        return Response(data, headers=email.message_from_bytes(headers).items())

    httpserver.expect_request(
        re.compile(r"/git/.*"), headers={"Authorization": expected_basic}
    ).respond_with_handler(serve_git)
    bearer = {"Authorization": f"Bearer {secret}"}
    lookup = f"/api/datasets/{dataset_id}"
    httpserver.expect_request(lookup, headers=bearer).respond_with_json(
        {"dataset": {"id": dataset_id}}
    )
    httpserver.expect_request(lookup).respond_with_data(status=401)
    with HTTPServer(host="127.0.0.1") as storage:
        storage.expect_request("/signed").respond_with_data(edf_bytes)
        httpserver.expect_request(
            f"/o/{dataset_id}/{annex_key}", headers=bearer
        ).respond_with_data(
            status=302, headers={"Location": storage.url_for("/signed")}
        )
        origin = httpserver.url_for("/").rstrip("/")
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
        assert len(storage.log) == 1
        assert "Authorization" not in storage.log[0][0].headers

        # 3. trust_existing=True re-run & metadata-only no_data=True
        nemar.download(dataset=dataset_id, target_dir=out, trust_existing=True)
        assert len(storage.log) == 1
        nodata_out = tmp_path / "nodata"
        monkeypatch.setattr("nemar._private.MULTIPART_THRESHOLD_BYTES", 32)
        nemar.download(
            dataset=dataset_id, target_dir=nodata_out, no_data=True, tag="latest"
        )
        assert (nodata_out / "dataset_description.json").is_file()
        assert not (nodata_out / "sub-01" / "eeg" / "sub-01_task-rest_eeg.edf").exists()

        # Guard existing targets and reject invalid tags before cloning.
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

        unrelated = tmp_path / "other"
        unrelated.mkdir()
        description = unrelated / "dataset_description.json"
        description.write_text('{"Name":"different study"}')
        with pytest.raises(LocalTargetError):
            nemar.download(dataset=dataset_id, target_dir=unrelated)
        assert description.read_text() == '{"Name":"different study"}'

        outside = tmp_path / "outside"
        outside.write_text("untouched")
        description.unlink()
        (unrelated / "dataset_description.json.part").symlink_to(outside)
        with pytest.raises(LocalTargetError):
            nemar.download(dataset=dataset_id, target_dir=unrelated)
        assert outside.read_text() == "untouched"

        storage.expect_oneshot_request("/signed").respond_with_data(
            b"BAD!" + edf_bytes[4:]
        )
        with pytest.raises(TransferError, match="Checksum mismatch"):
            nemar.download(
                dataset=dataset_id,
                target_dir=tmp_path / "corrupt",
                max_retries=0,
            )
        assert not (tmp_path / "corrupt" / edf.relative_to(out)).exists()
        assert not list((tmp_path / "corrupt").rglob("*.part"))
