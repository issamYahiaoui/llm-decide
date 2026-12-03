"""Assemble the browser playground into site/dist/playground.

The playground runs this repo's own wheel under Pyodide, served from the site itself (no CDN):

- the Pyodide runtime from its npm tarball, checked against the pinned sha512 integrity;
- pydantic and its dependencies as the exact versions in uv.lock, sha256-checked, using the
  wasm32 wheel of pydantic-core whose ABI matches the Pyodide runtime;
- a freshly built llm-decide wheel.

    uv run python scripts/build_playground.py
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "site/playground"
OUT = ROOT / "site/dist/playground"
CACHE = ROOT / "build/cache"
PAGE_FILES = ("playground.js", "playground.css", "presets.json")  # index.html: build_site.py


def download(url: str) -> bytes:
    cached = CACHE / hashlib.sha256(url.encode()).hexdigest()[:16] / url.rsplit("/", 1)[-1]
    if cached.exists():
        return cached.read_bytes()
    data = b""
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "llm-decide-site-build"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(data)
    return data


def _check(data: bytes, algorithm: str, expected: str, what: str) -> None:
    digest = hashlib.new(algorithm, data).digest()
    got = base64.b64encode(digest).decode() if algorithm == "sha512" else digest.hex()
    if got != expected:
        raise SystemExit(f"{what}: {algorithm} mismatch, expected {expected}, got {got}")


def vendor_pyodide(pin: dict[str, Any], dest: Path) -> dict[str, str]:
    """Extract the runtime files; return the runtime's lock info (python version, ABI)."""
    data = download(pin["tarball"])
    _check(data, "sha512", pin["integrity"].removeprefix("sha512-"), pin["tarball"])
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for name in pin["files"]:
            member = tar.extractfile(f"package/{name}")
            if member is None:
                raise SystemExit(f"{name} missing from {pin['tarball']}")
            (dest / name).write_bytes(member.read())
    info: dict[str, str] = json.loads((dest / "pyodide-lock.json").read_text())["info"]
    return info


def wheel_for(package: dict[str, Any], python_tag: str, platform_tag: str) -> dict[str, str]:
    """Pick the pure-Python wheel, or the one built for this Pyodide's Python and ABI."""
    wheels: list[dict[str, str]] = package.get("wheels", [])
    for wheel in wheels:
        name = wheel["url"].rsplit("/", 1)[-1]
        if name.endswith("-none-any.whl") or name.endswith(
            f"-{python_tag}-{python_tag}-{platform_tag}.whl"
        ):
            return wheel
    raise SystemExit(f"no {python_tag} {platform_tag} wheel for {package['name']} in uv.lock")


def vendor_wheels(names: list[str], info: dict[str, str], dest: Path) -> list[str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    packages = {p["name"]: p for p in lock["package"]}
    major, minor = info["python"].split(".")[:2]
    python_tag, platform_tag = f"cp{major}{minor}", f"pyemscripten_{info['abi_version']}_wasm32"
    dest.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for name in names:
        wheel = wheel_for(packages[name], python_tag, platform_tag)
        data = download(wheel["url"])
        _check(data, "sha256", wheel["hash"].removeprefix("sha256:"), wheel["url"])
        filename = wheel["url"].rsplit("/", 1)[-1]
        (dest / filename).write_bytes(data)
        files.append(filename)
    return files


def build_own_wheel(dest: Path) -> str:
    out = ROOT / "build/playground-wheel"
    shutil.rmtree(out, ignore_errors=True)
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(out)], check=True, cwd=ROOT)
    (wheel,) = out.glob("llm_decide-*.whl")
    shutil.copy2(wheel, dest / wheel.name)
    return wheel.name


def main() -> None:
    pin = json.loads((SRC / "runtime.json").read_text())
    shutil.rmtree(OUT, ignore_errors=True)
    info = vendor_pyodide(pin["pyodide"], OUT / "pyodide")
    wheels = vendor_wheels(pin["wheels"], info, OUT / "wheels")
    wheels.append(build_own_wheel(OUT / "wheels"))
    for name in PAGE_FILES:
        shutil.copy2(SRC / name, OUT / name)
    shutil.copy2(SRC / "verdict_playground.py", OUT / "verdict_playground.py")
    manifest = {"pyodide": pin["pyodide"]["version"], "python": info["python"], "wheels": wheels}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"playground built in {OUT.relative_to(ROOT)}: {size / 1e6:.1f} MB, wheels {wheels}")


if __name__ == "__main__":
    main()
