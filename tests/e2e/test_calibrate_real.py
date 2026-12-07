"""The real-model calibration path end to end, against a local OpenAI-compatible server.

`make calibrate-real` runs `calibrate --provider openai`, records the aggregate numbers and
regenerates the README table. Here the provider is a scripted HTTP server on localhost, so the
whole path runs with no network and no key.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from llm_decide.cli import main

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import numbers_table  # noqa: E402
import record_real_calibration  # noqa: E402

P_YES = 0.8


def _completion(body: dict[str, Any]) -> dict[str, Any]:
    top = {"yes": math.log(P_YES), "no": math.log(1 - P_YES)}
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "yes"},
                "logprobs": {
                    "content": [
                        {
                            "token": "yes",
                            "logprob": top["yes"],
                            "bytes": None,
                            "top_logprobs": [
                                {"token": t, "logprob": lp, "bytes": None} for t, lp in top.items()
                            ],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 60, "completion_tokens": 1, "total_tokens": 61},
    }


class _Handler(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append({"path": self.path, "auth": self.headers["Authorization"], **body})
        payload = json.dumps(_completion(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    _Handler.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: str) -> Path:
    shutil.copytree(ROOT / "questions", tmp_path / "questions")
    shutil.copytree(ROOT / "fixtures", tmp_path / "fixtures")
    monkeypatch.chdir(tmp_path)
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("LLM_DECIDE_PROVIDER", raising=False)
    monkeypatch.setenv("LLM_DECIDE_BASE_URL", server)
    monkeypatch.setenv("LLM_DECIDE_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_DECIDE_MODEL", "gpt-test-mini")
    monkeypatch.setenv("LLM_DECIDE_COMMIT", "abcdef0123456789")
    return tmp_path


def test_real_provider_run_is_recorded_without_scripted_answers(workdir: Path) -> None:
    code = main(
        [
            "calibrate",
            "fixtures/calibration.jsonl",
            "--set",
            "questions/reviews.toml",
            "--provider",
            "openai",
            "--out",
            "build/calibration-real.html",
            "--json",
            "build/calibration-real.json",
        ]
    )
    assert code == 0
    # every fixture went to the provider: the fixtures' scripted answers are fake-only
    assert len(_Handler.seen) == 40
    assert {r["model"] for r in _Handler.seen} == {"gpt-test-mini"}
    assert {r["auth"] for r in _Handler.seen} == {"Bearer sk-test"}
    assert all(r["logprobs"] is True for r in _Handler.seen)
    assert "gpt-test-mini" in (workdir / "build/calibration-real.html").read_text()

    out = workdir / "calibration-real.json"
    sys.argv = ["record", "build/calibration-real.json", "--out", str(out)]
    assert record_real_calibration.main() == 0
    record = json.loads(out.read_text())

    labels = [
        json.loads(line)["label"]
        for line in (workdir / "fixtures/calibration.jsonl").read_text().splitlines()
    ]
    accuracy = labels.count("yes") / len(labels)
    assert record["model"] == "gpt-test-mini"
    assert record["provider"] == "openai"
    assert record["method"] == "logprobs"
    assert record["items"] == 40
    assert record["failures"] == 0
    assert record["requests"] == 40
    assert record["commit"] == "abcdef0"
    assert record["accuracy"] == pytest.approx(accuracy, abs=1e-4)
    # one bin at 0.8 confidence: ECE is |accuracy - 0.8|
    assert record["ece"] == pytest.approx(abs(accuracy - P_YES), abs=1e-4)

    _, value, how = numbers_table.real_calibration_row(record)
    assert value == f"{record['ece']} (gpt-test-mini, logprobs)"
    assert "40 labelled reviews" in how
    assert record["date"] in how
    assert "`abcdef0`" in how
    # aggregate numbers only: no review text leaves the run
    assert "assembly" not in out.read_text()
