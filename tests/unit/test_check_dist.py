"""The PyPI page is the README with absolute links, and the release only publishes when enabled."""

from __future__ import annotations

import re
import sys
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from check_dist import main, problems, read_metadata  # noqa: E402

PYPROJECT: dict[str, Any] = tomllib.loads((ROOT / "pyproject.toml").read_text())
VERSION: str = PYPROJECT["project"]["version"]


def pypi_readme() -> str:
    """Apply the build hook's substitutions to the README, as the wheel build does."""
    hook = PYPROJECT["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]
    text = "".join((ROOT / fragment["path"]).read_text() for fragment in hook["fragments"])
    for sub in hook["substitutions"]:
        text = re.sub(sub["pattern"], sub["replacement"], text)
    return text


def wheel(tmp_path: Path, body: str, version: str = VERSION) -> Path:
    path = tmp_path / f"llm_decide-{version}-py3-none-any.whl"
    metadata = (
        f"Metadata-Version: 2.4\nName: llm-decide\nVersion: {version}\n"
        f"Description-Content-Type: text/markdown\n\n{body}"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"llm_decide-{version}.dist-info/METADATA", metadata)
    return path


def test_the_readme_has_no_relative_links_after_the_build_substitutions(tmp_path: Path) -> None:
    body = pypi_readme()

    assert problems(read_metadata(wheel(tmp_path, body)), VERSION) == []
    assert 'src="https://raw.githubusercontent.com/issamYahiaoui/llm-decide/main/assets/' in body
    assert "](https://github.com/issamYahiaoui/llm-decide/blob/main/LICENSE)" in body


def test_relative_images_links_and_theme_fragments_are_reported(tmp_path: Path) -> None:
    body = (
        '<img src="assets/demo.gif">\n'
        '<img src="https://example.com/a.svg#gh-dark-mode-only">\n'
        "See [the ADR](docs/adr/0001.md), [top](#quickstart) and [site](https://example.com).\n"
    )

    found = problems(read_metadata(wheel(tmp_path, body)), VERSION)

    assert found == [
        "relative image: assets/demo.gif",
        "relative link: docs/adr/0001.md",
        "GitHub-only theme fragment left in the long description",
    ]


def test_a_version_that_differs_from_pyproject_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = wheel(tmp_path, "# Verdict\n", version="0.0.1")

    assert main([str(path)]) == 1
    assert f"version 0.0.1 != pyproject {VERSION}" in capsys.readouterr().err


def test_a_clean_wheel_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(wheel(tmp_path, "# Verdict\n"))]) == 0
    assert "ready for PyPI" in capsys.readouterr().out


def test_the_release_publishes_only_a_new_release_and_only_when_enabled() -> None:
    workflow = (ROOT / ".github/workflows/release.yml").read_text()
    job = workflow.split("\n  publish-pypi:\n", 1)[1].split("\n  deploy:\n", 1)[0]

    assert "needs.release.outputs.released == 'true'" in job
    assert "vars.PYPI_PUBLISH == 'true'" in job
    assert "if: false" not in job
    assert "id-token: write" in job
    # Trusted publishing only: no long-lived token anywhere in the job.
    assert "password" not in job
    assert "secrets." not in job
