"""`prepare-submit`: lint -> package -> verify -> submit dry-run, stopping at the first failure.

On success the result is `ready_for_confirmation`: the zip, the public-upload preview and the
exact `submit --confirm-public` argv to run once the submitter agrees to a public upload. This
stage never reads a Hugging Face token and never uploads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .handoff import SUBMISSION_REPO, destination, submit_command
from .workspace import Workspace

def _warning(repo: str) -> str:
    return (
        "Running next_command uploads the zip as a public pull request on Hugging Face "
        f"({repo}); the files are public as soon as they are uploaded. Show the preview "
        "to the submitter and run it only after they explicitly agree to the public upload. "
        "next_command is bound to the previewed zip sha256: if the zip changes, re-run "
        "prepare-submit."
    )


PUBLIC_WARNING = _warning(SUBMISSION_REPO)


def _fail(stage: str, errors: list[str], **extra: Any) -> dict[str, Any]:
    return {"result": "fail", "stage": stage, "errors": errors, **extra}


def _exc(err: Exception) -> list[str]:
    return [f"{type(err).__name__}: {err}"]


def _recorded_pr(ws: Workspace) -> tuple[str, int | None]:
    """The repo and PR of the last successful upload, so a re-preparation updates that PR."""
    ev = ws.read_evidence("submit") or {}
    if ev.get("result") == "pass" and ev.get("pr_num") and ev.get("repo"):
        return str(ev["repo"]), int(ev["pr_num"])
    return SUBMISSION_REPO, None


def prepare_submit(
    ws: Workspace,
    *,
    out_dir: Path | None = None,
    hf_username: str | None = None,
    catalog: Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    out = _prepare(ws, out_dir=out_dir, hf_username=hf_username, catalog=catalog,
                   offline=offline)
    # The latest preparation gates the real `submit`: a failure blocks pushing an older package.
    if ws.root.is_dir():
        if out["result"] == "pass":
            record = {"zip": out["zip"], "zip_sha256": out["preview"]["zip_sha256"],
                      "repo": out["preview"]["repo"], "update_pr": out["preview"]["update_pr"]}
        else:
            record = {"failed_stage": out["stage"], "errors": out["errors"]}
        ws.write_evidence("prepare_submit", out["result"], record)
    return out


def _prepare(
    ws: Workspace,
    *,
    out_dir: Path | None,
    hf_username: str | None,
    catalog: Path | None,
    offline: bool,
) -> dict[str, Any]:
    from .lint import lint
    from .package import _check_gated_evidence, package, verify
    from .submit import submit

    try:
        linted = lint(ws, catalog=catalog, offline=offline)
        if linted.get("result") != "pass":
            return _fail("lint", list(linted.get("errors") or [f"lint result is {linted.get('result')}"]),
                         warnings=linted.get("warnings", []))
        _check_gated_evidence(ws)
    except Exception as err:  # noqa: BLE001 - report the failed stage, never a traceback
        return _fail("lint", _exc(err))

    try:
        packed = package(ws, out_dir=Path(out_dir).resolve() if out_dir else None,
                         hf_username=hf_username)
    except Exception as err:  # noqa: BLE001
        return _fail("package", _exc(err))
    zpath = Path(packed["zip"]).resolve()

    try:
        check = verify(zpath)
    except Exception as err:  # noqa: BLE001
        return _fail("verify", _exc(err), zip=str(zpath))
    if check.get("result") != "pass":
        return _fail("verify", list(check.get("errors", [])), zip=str(zpath))

    repo, pr = _recorded_pr(ws)
    try:
        preview = submit(ws, zip_path=zpath, repo=repo, pr=pr, dry_run=True)
    except Exception as err:  # noqa: BLE001
        return _fail("submit_dry_run", _exc(err), zip=str(zpath))

    return {
        "result": "pass",
        "stage": "ready_for_confirmation",
        "requires_confirmation": True,
        "warning": _warning(repo),
        "destination": destination(repo),
        "zip": str(zpath),
        "zip_sha256": preview["zip_sha256"],
        "zip_bytes": preview["zip_bytes"],
        "warnings": list(linted.get("warnings", [])) + list(packed.get("warnings", [])),
        "preview": preview,
        "next_command": submit_command(ws, zpath, repo=repo, pr=pr,
                                       expected_sha256=preview["zip_sha256"]),
    }
