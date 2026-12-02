"""Regressions for three reviewed gaps in the prepare-submit -> submit hand-off.

Strategy: the real CLI, lint, package, verify and submit code run on the tiny bundle from
`test_prepare_submit.ready`; only the Hugging Face transport (`submit._api`) is faked. The fake
records the bytes it was asked to upload so the tests can compare them with the hash the
submitter saw in the preview.

- I1: after a submission is recorded, a second prepare-submit must preview and hand back an
  update of the recorded PR on the recorded repo, never a second `create_pr`.
- I2: the confirmed argv is bound to the previewed zip hash (`--expected-sha256`); a zip changed
  after the preview (repackaged, or swapped while submit runs) must never be uploaded.
- I3: once a later prepare-submit fails lint, the old prepared argv and a manual `submit --pr`
  must not push the stale package; a fresh passing prepare-submit re-enables updates.
"""

import hashlib
import shutil
from pathlib import Path

import pytest

from sparrow_uploader import submit as submit_mod
from test_prepare_submit import DEFAULT_REPO, _cli, _opt, _prepare, ready  # noqa: F401
from test_submit import FakeApi

CUSTOM_REPO = "someone/test-submission-repo"


class RecordingApi(FakeApi):
    """FakeApi that also records the sha256 of the zip it was asked to upload."""

    def upload_folder(self, **kw):
        folder = Path(kw["folder_path"])
        zips = list(folder.glob("*.zip"))
        kw = {**kw, "zip_sha256": [hashlib.sha256(z.read_bytes()).hexdigest() for z in zips]}
        return super().upload_folder(**kw)


def _forbid_hf(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def forbidden(*_a, **_kw):
        raise AssertionError("prepare-submit touched Hugging Face auth/transport")

    monkeypatch.setattr(submit_mod, "_api", forbidden)


def _allow_hf(monkeypatch, api_factory):
    monkeypatch.setattr(submit_mod, "_api", api_factory)
    monkeypatch.setenv("HF_TOKEN", "hf_test")


def _prepared(capsys, monkeypatch, tmp_path, mid):
    _forbid_hf(monkeypatch)
    rc, out = _prepare(capsys, tmp_path / "ws", mid, tmp_path / "dist", "--offline")
    assert rc == 0, out
    return out


def _run(capsys, argv):
    assert argv[0] == "sparrow-uploader", argv
    return _cli(capsys, *argv[1:])


# --------------------------------------------------------------------------- I1


@pytest.mark.parametrize("custom_repo", [None, CUSTOM_REPO], ids=["default-repo", "custom-repo"])
def test_second_prepare_after_submit_updates_recorded_pr_instead_of_creating_new(
    ready, tmp_path, capsys, monkeypatch, custom_repo  # noqa: F811
):
    mid, _ = ready
    fake = RecordingApi()
    prep1 = _prepared(capsys, monkeypatch, tmp_path, mid)
    _allow_hf(monkeypatch, lambda token: fake)
    first = prep1["next_command"] + (["--repo", custom_repo] if custom_repo else [])
    rc, sub1 = _run(capsys, first)
    assert rc == 0, sub1
    recorded_repo = custom_repo or DEFAULT_REPO
    assert sub1["pr_num"] == 7 and sub1["repo"] == recorded_repo
    assert fake.uploads[0].get("create_pr") is True

    prep2 = _prepared(capsys, monkeypatch, tmp_path, mid)
    assert prep2["preview"]["update_pr"] == 7, prep2["preview"]
    assert prep2["preview"]["repo"] == recorded_repo, prep2["preview"]

    _allow_hf(monkeypatch, lambda token: fake)
    rc, sub2 = _run(capsys, prep2["next_command"])
    assert rc == 0, sub2
    assert len(fake.uploads) == 2
    second = fake.uploads[1]
    assert second["repo_id"] == recorded_repo
    assert second.get("revision") == "refs/pr/7"
    assert "create_pr" not in second, "a second PR was opened instead of updating PR 7"
    assert sub2["pr_num"] == 7 and sub2["repo"] == recorded_repo


# --------------------------------------------------------------------------- I2


def test_prepared_argv_is_bound_to_previewed_zip_hash(ready, tmp_path, capsys, monkeypatch):  # noqa: F811
    mid, _ = ready
    prep = _prepared(capsys, monkeypatch, tmp_path, mid)
    cmd = prep["next_command"]
    assert "--expected-sha256" in cmd, cmd
    assert _opt(cmd, "--expected-sha256") == prep["preview"]["zip_sha256"] == prep["zip_sha256"]


def test_repackaged_zip_after_preview_is_not_uploaded_by_old_prepared_argv(
    ready, tmp_path, capsys, monkeypatch  # noqa: F811
):
    mid, _ = ready
    prep = _prepared(capsys, monkeypatch, tmp_path, mid)
    zpath = Path(prep["zip"])
    # same output path, different submitter -> different bytes at the previewed path
    rc, repacked = _cli(capsys, "package", "--model-id", mid, "--workspace", tmp_path / "ws",
                        "--out", tmp_path / "dist", "--hf-username", "someone-else")
    assert rc == 0, repacked
    assert Path(repacked["zip"]).resolve() == zpath
    assert repacked["zip_sha256"] != prep["zip_sha256"]

    fake = RecordingApi()
    _allow_hf(monkeypatch, lambda token: fake)
    rc, out = _run(capsys, prep["next_command"])
    assert rc != 0, out
    assert fake.uploads == [], "a zip that differs from the preview was uploaded"
    assert "prepare" in str(out.get("error", out.get("errors", ""))).lower(), out


def test_submit_without_expected_sha256_still_works(ready, tmp_path, capsys, monkeypatch):  # noqa: F811
    mid, _ = ready
    prep = _prepared(capsys, monkeypatch, tmp_path, mid)
    fake = RecordingApi()
    _allow_hf(monkeypatch, lambda token: fake)
    rc, out = _cli(capsys, "submit", "--model-id", mid, "--workspace", tmp_path / "ws",
                   "--zip", prep["zip"], "--confirm-public")
    assert rc == 0, out
    assert len(fake.uploads) == 1


def test_zip_swapped_during_submit_is_never_uploaded_with_different_bytes(
    ready, tmp_path, capsys, monkeypatch  # noqa: F811
):
    mid, _ = ready
    prep = _prepared(capsys, monkeypatch, tmp_path, mid)
    zpath = Path(prep["zip"])
    original = zpath.read_bytes()
    # build a different, valid zip for the same model, then put the original back
    rc, repacked = _cli(capsys, "package", "--model-id", mid, "--workspace", tmp_path / "ws",
                        "--out", tmp_path / "dist", "--hf-username", "someone-else")
    assert rc == 0, repacked
    swapped = zpath.read_bytes()
    assert hashlib.sha256(swapped).hexdigest() != prep["zip_sha256"]
    zpath.write_bytes(original)
    assert hashlib.sha256(zpath.read_bytes()).hexdigest() == prep["zip_sha256"]

    fake = RecordingApi()

    def api_factory(token):
        # the only hook: the transport is built after submit's initial checks; swap the source
        zpath.write_bytes(swapped)
        return fake

    _allow_hf(monkeypatch, api_factory)
    rc, out = _run(capsys, prep["next_command"])
    uploaded = [h for up in fake.uploads for h in up["zip_sha256"]]
    assert all(h == prep["zip_sha256"] for h in uploaded), (
        "uploaded zip bytes differ from the verified/previewed hash", uploaded, out)
    if rc != 0:
        assert fake.uploads == [], out
    else:
        assert uploaded == [prep["zip_sha256"]], out


# --------------------------------------------------------------------------- I3


def test_failed_reprepare_blocks_old_argv_and_manual_pr_update_until_fresh_pass(
    ready, tmp_path, capsys, monkeypatch  # noqa: F811
):
    mid, ws = ready
    fake = RecordingApi()
    prep1 = _prepared(capsys, monkeypatch, tmp_path, mid)
    _allow_hf(monkeypatch, lambda token: fake)
    rc, sub1 = _run(capsys, prep1["next_command"])
    assert rc == 0 and sub1["pr_num"] == 7, sub1

    parity = ws.evidence_path("parity_pipeline")
    saved = tmp_path / "parity_pipeline.saved"
    shutil.copy2(parity, saved)
    parity.unlink()

    _forbid_hf(monkeypatch)
    rc, bad = _prepare(capsys, tmp_path / "ws", mid, tmp_path / "dist", "--offline")
    assert rc != 0 and bad["result"] == "fail" and bad["stage"] == "lint", bad

    _allow_hf(monkeypatch, lambda token: fake)
    rc, out = _run(capsys, prep1["next_command"])
    assert rc != 0, ("old prepared argv pushed a package after a failed prepare", out)
    assert len(fake.uploads) == 1
    rc, out = _cli(capsys, "submit", "--model-id", mid, "--workspace", tmp_path / "ws",
                   "--pr", "7", "--confirm-public")
    assert rc != 0, ("manual submit --pr pushed a package after a failed prepare", out)
    assert len(fake.uploads) == 1

    shutil.copy2(saved, parity)
    prep2 = _prepared(capsys, monkeypatch, tmp_path, mid)
    _allow_hf(monkeypatch, lambda token: fake)
    rc, sub2 = _run(capsys, prep2["next_command"])
    assert rc == 0, sub2
    assert len(fake.uploads) == 2
