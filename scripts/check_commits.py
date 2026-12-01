"""Fail if any commit subject in a range is not a conventional commit.

python scripts/check_commits.py origin/main..HEAD
"""

from __future__ import annotations

import re
import subprocess
import sys

PATTERN = re.compile(
    r"^(build|chore|ci|docs|feat|fix|perf|refactor|revert|style|test)(\([\w./-]+\))?!?: \S.{0,99}$"
)
ALLOWED = re.compile(r"^(Merge (branch|pull request|remote-tracking branch) |chore\(release\): )")


def main(rev_range: str) -> int:
    subjects = subprocess.run(
        ["git", "log", "--no-merges", "--format=%s", rev_range],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    bad = [s for s in subjects if not (PATTERN.match(s) or ALLOWED.match(s))]
    for s in bad:
        print(f"not a conventional commit: {s}", file=sys.stderr)
    print(f"checked {len(subjects)} commit(s), {len(bad)} bad")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "HEAD~1..HEAD"))
