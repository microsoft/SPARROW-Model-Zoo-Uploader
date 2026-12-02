"""`prepare-submit`: lint -> package -> verify -> submit dry-run, then hand back the exact
confirmed `submit` argv; plus the `next_command` hand-offs added to `package` and `submit`.

Strategy: drive the real CLI (`main`) on a tiny ONNX bundle in a tmp workspace. The real lint,
package, verify and submit code run; only external integrations are faked: the `spe` engine
(`list_models`, `run_spe`, via the release-audit helpers) and the Hugging Face client
(`submit._api`). prepare-submit must never touch auth or the network, so in its tests `_api` and
`_token` raise.

Critical behaviours pinned:
- success is `ready_for_confirmation` with a public-upload warning, a verified zip, the dry-run
  preview and an absolute, runnable `submit --confirm-public` argv;
- prepare-submit runs lint itself: a stale synthetic lint pass, missing/failed/skipped/
  needs_decision parity or a catalog collision blocks at stage `lint` with no zip and no command;
- the returned argv chain prepare-submit -> submit -> status works end to end.
"""

import json
from pathlib import Path

import pytest

from sparrow_uploader import submit as submit_mod
from sparrow_uploader.cli import main
from sparrow_uploader.workspace import sha256_file
from test_package_install import _bundle as _synthetic_bundle
from test_release_audit import _bundle, _make_lint_pass
from test_submit import FakeApi

DEFAULT_REPO = "ai-for-good-lab/sparrow-model-zoo-submission"


def _cli(capsys, *argv):
    capsys.readouterr()
    rc = main([str(a) for a in argv])
    return rc, json.loads(capsys.readouterr().out)


def _opt(argv, flag):
    assert flag in argv, (flag, argv)
    return argv[argv.index(flag) + 1]


@pytest.fixture
def no_auth(monkeypatch):
    """prepare-submit must neither read a token nor build an HF client."""
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def forbidden(*_a, **_kw):
        raise AssertionError("prepare-submit touched Hugging Face auth/transport")

    monkeypatch.setattr(submit_mod, "_api", forbidden)
    monkeypatch.setattr(submit_mod, "_token", forbidden)


@pytest.fixture
def ready(run, tmp_path, monkeypatch):
    """A bundle whose real offline lint passes (engine faked)."""
    mid, ws = _bundle(run, tmp_path)
    _make_lint_pass(run, ws, mid, tmp_path, monkeypatch)
    return mid, ws


def _prepare(capsys, ws_root, mid, out, *extra):
    return _cli(capsys, "prepare-submit", "--model-id", mid, "--workspace", ws_root,
                "--out", out, *extra)


def _assert_blocked(rc, out, stage, dist):
    assert rc != 0 and out["result"] == "fail", out
    assert out["stage"] == stage, out
    assert "next_command" not in out, out
    assert not list(Path(dist).glob("*.zip")), "a zip was built after a failed gate"


def test_prepare_submit_success_is_ready_for_confirmation(ready, tmp_path, capsys, no_auth):
    mid, ws = ready
    dist = tmp_path / "dist"
    rc, out = _prepare(capsys, tmp_path / "ws", mid, dist, "--offline")
    assert rc == 0, out
    assert out["result"] == "pass" and out["stage"] == "ready_for_confirmation"
    assert out["requires_confirmation"] is True
    assert "public" in json.dumps(out.get("warning") or out.get("warnings")).lower()
    assert out["destination"] == {"service": "huggingface", "repo": DEFAULT_REPO,
                                  "repo_type": "model"}
    zpath = Path(out["zip"])
    assert zpath.is_absolute() and zpath.parent == dist.resolve() and zpath.is_file()
    assert out["zip_sha256"] == sha256_file(zpath) and out["zip_bytes"] == zpath.stat().st_size
    # actual lint ran during prepare-submit and recorded a pass
    assert ws.read_evidence("lint")["result"] == "pass"
    # preview is the existing submit dry-run, unchanged
    rc, dry = _cli(capsys, "submit", "--model-id", mid, "--workspace", tmp_path / "ws",
                   "--zip", zpath, "--dry-run")
    assert rc == 0 and out["preview"] == dry
    cmd = out["next_command"]
    assert cmd[:2] == ["sparrow-uploader", "submit"] and "--confirm-public" in cmd
    assert _opt(cmd, "--model-id") == mid
    assert Path(_opt(cmd, "--workspace")) == (tmp_path / "ws").resolve()
    assert Path(_opt(cmd, "--workspace")).is_absolute()
    assert Path(_opt(cmd, "--zip")) == zpath and Path(_opt(cmd, "--zip")).is_absolute()


def test_prepare_submit_runs_real_lint_instead_of_trusting_a_recorded_pass(
    run, initialised, tmp_path, capsys, no_auth
):
    # synthetic lint.json says pass, but smoke/parity evidence does not exist
    mid, _ = _synthetic_bundle(run, initialised, tmp_path)
    dist = tmp_path / "dist"
    rc, out = _prepare(capsys, tmp_path / "ws", mid, dist, "--offline")
    _assert_blocked(rc, out, "lint", dist)


@pytest.mark.parametrize("stage,result", [
    ("parity_pipeline", None), ("parity_raw", "fail"),
    ("parity_pipeline", "skipped"), ("parity_pipeline", "needs_decision"),
], ids=["missing", "failed", "skipped", "needs_decision"])
def test_prepare_submit_blocks_on_bad_parity_evidence(
    ready, tmp_path, capsys, no_auth, stage, result
):
    mid, ws = ready
    if result is None:
        ws.evidence_path(stage).unlink()
    else:
        ev = ws.read_evidence(stage)
        ev.pop("result")
        for k in ("schema_version", "stage", "model_id", "uploader_version", "created_at"):
            ev.pop(k, None)
        ws.write_evidence(stage, result, ev)
    dist = tmp_path / "dist"
    rc, out = _prepare(capsys, tmp_path / "ws", mid, dist, "--offline")
    _assert_blocked(rc, out, "lint", dist)


def test_prepare_submit_uses_local_catalog_and_blocks_on_id_collision(
    ready, tmp_path, capsys, no_auth
):
    mid, _ = ready
    cat = tmp_path / "catalog.toml"
    cat.write_text(f'[[model]]\nid = "{mid}"\ndomain = "general"\ntask = "classifier"\n')
    dist = tmp_path / "dist"
    rc, out = _prepare(capsys, tmp_path / "ws", mid, dist, "--catalog", cat)
    _assert_blocked(rc, out, "lint", dist)
    assert "collides" in json.dumps(out)


def test_prepare_submit_reports_package_stage_failure(ready, tmp_path, capsys, no_auth):
    mid, _ = ready
    not_a_dir = tmp_path / "dist"
    not_a_dir.write_text("a file where the output directory should be")
    rc, out = _prepare(capsys, tmp_path / "ws", mid, not_a_dir, "--offline")
    assert rc != 0 and out["result"] == "fail" and out["stage"] == "package", out
    assert "next_command" not in out and "preview" not in out


def test_returned_commands_chain_prepare_submit_to_submit_to_status(
    ready, tmp_path, capsys, monkeypatch
):
    mid, _ = ready
    monkeypatch.chdir(tmp_path)  # relative --workspace must come back absolute
    monkeypatch.delenv("HF_TOKEN", raising=False)
    fake = FakeApi()
    rc, prep = _cli(capsys, "prepare-submit", "--model-id", mid, "--workspace", "ws",
                    "--out", "dist", "--offline")
    assert rc == 0, prep
    assert fake.uploads == []

    monkeypatch.setattr(submit_mod, "_api", lambda token: fake)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.chdir(tmp_path / "dist")  # the argv must not depend on the caller's cwd
    assert prep["next_command"][0] == "sparrow-uploader"
    rc, sub = _cli(capsys, *prep["next_command"][1:])
    assert rc == 0, sub
    assert len(fake.uploads) == 1 and fake.uploads[0]["repo_id"] == DEFAULT_REPO
    status_cmd = sub["next_command"]
    assert status_cmd[:2] == ["sparrow-uploader", "status"]
    assert _opt(status_cmd, "--repo") == DEFAULT_REPO and _opt(status_cmd, "--pr") == "7"
    assert Path(_opt(status_cmd, "--workspace")) == (tmp_path / "ws").resolve()

    rc, st = _cli(capsys, *status_cmd[1:])
    assert rc == 0, st
    assert st["pr_num"] == 7 and st["status"] == "open"


def test_package_success_points_to_prepare_submit(run, initialised, tmp_path, capsys,
                                                  monkeypatch):
    mid, _ = _synthetic_bundle(run, initialised, tmp_path)
    monkeypatch.chdir(tmp_path)
    rc, out = _cli(capsys, "package", "--model-id", mid, "--workspace", "ws", "--out", "dist")
    assert rc == 0 and out["result"] == "pass", out
    assert out["destination"]["repo"] == DEFAULT_REPO
    cmd = out["next_command"]
    assert cmd[:2] == ["sparrow-uploader", "prepare-submit"]
    assert _opt(cmd, "--model-id") == mid
    assert Path(_opt(cmd, "--workspace")) == (tmp_path / "ws").resolve()


def test_submit_success_status_command_carries_actual_repo_and_pr(
    run, initialised, tmp_path, capsys, monkeypatch
):
    mid, _ = _synthetic_bundle(run, initialised, tmp_path)
    assert run("package", "--model-id", mid, "--out", str(tmp_path / "dist"))[0] == 0
    fake = FakeApi()
    monkeypatch.setattr(submit_mod, "_api", lambda token: fake)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    rc, out = _cli(capsys, "submit", "--model-id", mid, "--workspace", tmp_path / "ws",
                   "--repo", "someone/other-repo", "--pr", "12", "--confirm-public")
    assert rc == 0, out
    cmd = out["next_command"]
    assert cmd[:2] == ["sparrow-uploader", "status"]
    assert _opt(cmd, "--repo") == "someone/other-repo" and _opt(cmd, "--pr") == "12"
    assert _opt(cmd, "--model-id") == mid
    assert Path(_opt(cmd, "--workspace")).is_absolute()
