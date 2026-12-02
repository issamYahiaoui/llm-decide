"""The git commit a run belongs to, for tagging evaluation results."""

from __future__ import annotations

import os
import subprocess


def current_commit() -> str | None:
    """`LLM_DECIDE_COMMIT`, then `GITHUB_SHA`, then `git rev-parse HEAD`; None outside a repo."""
    for var in ("LLM_DECIDE_COMMIT", "GITHUB_SHA"):
        if value := os.environ.get(var):
            return value
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None
