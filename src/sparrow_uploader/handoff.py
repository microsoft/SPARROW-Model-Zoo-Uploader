"""Contributor hand-off: the one submission destination and the exact next `sparrow-uploader`
argv each stage returns. Every path in a returned argv is absolute so it runs from any cwd.

Contributors submit to the Hugging Face submission repo only. Publishing to the zoo (Zenodo
release, catalog row) is done by the zoo maintainers after review, never by this tool."""

from __future__ import annotations

from pathlib import Path

from .workspace import Workspace

SUBMISSION_REPO = "ai-for-good-lab/sparrow-model-zoo-submission"
PROG = "sparrow-uploader"


def destination(repo: str = SUBMISSION_REPO) -> dict[str, str]:
    return {"service": "huggingface", "repo": repo, "repo_type": "model"}


def _base(sub: str, ws: Workspace) -> list[str]:
    # ws.root is already resolved: <workspace root>/<model_id>
    return [PROG, sub, "--model-id", ws.model_id, "--workspace", str(ws.root.parent)]


def prepare_submit_command(
    ws: Workspace, out_dir: Path | None = None, hf_username: str | None = None
) -> list[str]:
    cmd = _base("prepare-submit", ws)
    if out_dir is not None:
        cmd += ["--out", str(Path(out_dir).resolve())]
    if hf_username:
        cmd += ["--hf-username", hf_username]
    return cmd


def submit_command(
    ws: Workspace,
    zip_path: Path,
    *,
    repo: str = SUBMISSION_REPO,
    pr: int | None = None,
    expected_sha256: str | None = None,
) -> list[str]:
    cmd = _base("submit", ws) + ["--zip", str(Path(zip_path).resolve())]
    if repo != SUBMISSION_REPO or pr is not None:
        cmd += ["--repo", repo]
    if pr is not None:
        cmd += ["--pr", str(int(pr))]
    if expected_sha256:
        cmd += ["--expected-sha256", expected_sha256]
    return cmd + ["--confirm-public"]


def status_command(ws: Workspace, repo: str, pr: int) -> list[str]:
    return _base("status", ws) + ["--repo", repo, "--pr", str(int(pr))]
