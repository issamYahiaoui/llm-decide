# 0016 Publishing to PyPI with trusted publishing

Status: accepted, 2026-12-16

## Context

Until now the only way to install Verdict outside a clone was from the Git URL. The release
workflow had a PyPI job, but it was switched off and would have published even when
semantic-release cut no release. A PyPI page also renders the README without the repository
around it, so every relative link (ADRs, the license, the demo GIF) and the GitHub-only
light and dark banner pair would be broken there.

## Decision

- **Trusted publishing (OIDC), no token.** PyPI is told to trust the `Release` workflow in this
  repository and the `pypi` GitHub environment. The upload job gets `id-token: write` and nothing
  else; there is no API token to store, rotate or leak.
- **Build apart from upload.** A `dist` job builds the wheel and sdist from the release tag,
  checks them, and hands them over as an artifact. Only the small `publish-pypi` job runs with
  the publishing identity, and it runs no project code.
- **Only a new release, only when switched on.** Both jobs run only when semantic-release created
  a tag. The upload also needs the `PYPI_PUBLISH` repository variable set to `true`, so a fork or
  a repository without a configured publisher skips it with a notice instead of failing the
  release.
- **A PyPI-ready README at build time.** The `hatch-fancy-pypi-readme` build hook makes every
  relative link and image absolute, drops the dark-mode banner and uses `assets/social.png` for
  the light one. The README in the repository is unchanged.
- **Checked on every pull request.** CI builds the distribution, runs `scripts/check_dist.py`
  (version matches `pyproject.toml`, Markdown description, no relative link or theme fragment
  left) and `twine check --strict`, then installs the wheel into a clean environment and runs the
  CLI on the fake provider.

## Consequences

- To turn publishing on, a maintainer adds a pending publisher on PyPI for project `llm-decide`
  (owner `issamYahiaoui`, repository `llm-decide`, workflow `release.yml`, environment `pypi`) and
  sets the `PYPI_PUBLISH` repository variable to `true`. The next release uploads.
- A PyPI version cannot be replaced. If an upload fails after the tag is cut, the fix ships in the
  next release rather than by re-uploading the same version.
- The build now needs one more build-time package, fetched by the build frontend; it is not a
  runtime dependency.
