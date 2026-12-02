"""`prepare-submit`: lint -> package -> verify -> submit dry-run, stopping at the first failure.

On success the result is `ready_for_confirmation`: the zip, the public-upload preview and the
exact `submit --confirm-public` argv to run once the submitter agrees to a public upload. This
stage never reads a Hugging Face token and never uploads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .handoff import SUBMISSION_REPO, destination, submit_command
from .workspace import Workspace

PUBLIC_WARNING = (
    "Running next_command uploads the zip as a public pull request on Hugging Face "
    f"({SUBMISSION_REPO}); the files are public as soon as they are uploaded. Show the preview "
    "to the submitter and run it only after they explicitly agree to the public upload."
)


def _fail(stage: str, errors: list[str], **extra: Any) -> dict[str, Any]:
    return {"result": "fail", "stage": stage, "errors": errors, **extra}


def _exc(err: Exception) -> list[str]:
    return [f"{type(err).__name__}: {err}"]


def prepare_submit(
    ws: Workspace,
    *,
    out_dir: Path | None = None,
    hf_username: str | None = None,
    catalog: Path | None = None,
    offline: bool = False,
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

    try:
        preview = submit(ws, zip_path=zpath, dry_run=True)
    except Exception as err:  # noqa: BLE001
        return _fail("submit_dry_run", _exc(err), zip=str(zpath))

    return {
        "result": "pass",
        "stage": "ready_for_confirmation",
        "requires_confirmation": True,
        "warning": PUBLIC_WARNING,
        "destination": destination(),
        "zip": str(zpath),
        "zip_sha256": packed["zip_sha256"],
        "zip_bytes": packed["zip_bytes"],
        "warnings": list(linted.get("warnings", [])) + list(packed.get("warnings", [])),
        "preview": preview,
        "next_command": submit_command(ws, zpath),
    }
