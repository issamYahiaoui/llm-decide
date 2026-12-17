"""The Grafana dashboard queries what the code emits, and compose provisions it.

No Grafana here: the metric and attribute names come from running the real OpenTelemetry
pipeline against in-memory exporters, translated the way Prometheus and Loki store OTLP data.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import Histogram, InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from llm_decide import FailureKind, FakeProvider, Scripted
from llm_decide.adapters.files import load_fixtures, load_question_set
from llm_decide.adapters.otel import Telemetry
from llm_decide.application.calibrate import calibrate
from llm_decide.application.decide import Decider

DATASOURCES = {"prometheus", "loki", "tempo"}
# PromQL keywords and functions that look like names in a query
PROMQL_WORDS = {"sum", "by", "on", "group_left", "max_over_time", "histogram_quantile", "le"}


def prometheus_name(name: str, unit: str) -> str:
    """OTLP metric name as Prometheus stores it: dots to underscores, unit as a suffix."""
    base = name.replace(".", "_")
    if unit and not unit.startswith("{"):
        base += "_" + {"s": "seconds", "ms": "milliseconds", "By": "bytes"}.get(unit, unit)
    return base


def stored_name(attribute: str) -> str:
    """Attribute as a Prometheus label or Loki structured metadata key."""
    return attribute.replace(".", "_")


class Emitted:
    def __init__(self) -> None:
        self.metrics: set[str] = set()
        self.labels: set[str] = {"job", "instance", "le"}
        self.log_attributes: set[str] = {"service_name"}
        self.evaluation_names: set[str] = set()


@pytest.fixture
def emitted(root: Path) -> Emitted:
    """Run a calibration with one failing request through the real telemetry pipeline."""
    reader = InMemoryMetricReader()
    logs = InMemoryLogRecordExporter()
    telemetry = Telemetry.from_env(
        {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector.test:4318"},
        span_exporter=InMemorySpanExporter(),
        log_exporter=logs,
        metric_reader=reader,
    )
    assert telemetry is not None
    fixtures = load_fixtures(root / "fixtures" / "calibration.jsonl")
    script = {f.subject: f.scripted for f in fixtures if f.scripted is not None}
    script[fixtures[0].subject] = Scripted(error=FailureKind.TIMEOUT)
    provider = telemetry.instrument(FakeProvider(script))
    qs = load_question_set(root / "questions" / "reviews.toml")
    run = asyncio.run(calibrate(Decider(provider, "fake-1"), qs, fixtures, "fake-1"))
    telemetry.record_calibration(run, "feedbeef")

    out = Emitted()
    data = reader.get_metrics_data()
    assert data is not None
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                base = prometheus_name(metric.name, metric.unit or "")
                assert isinstance(metric.data, Histogram)
                out.metrics |= {f"{base}_bucket", f"{base}_sum", f"{base}_count"}
                for point in metric.data.data_points:
                    out.labels |= {stored_name(k) for k in (point.attributes or {})}
    telemetry.shutdown()
    for record in logs.get_finished_logs():
        attributes = dict(record.log_record.attributes or {})
        out.log_attributes |= {stored_name(k) for k in attributes}
        out.evaluation_names.add(str(attributes.get("gen_ai.evaluation.name")))
    return out


@pytest.fixture
def dashboard(root: Path) -> dict[str, Any]:
    return json.loads((root / "ops" / "grafana" / "dashboards" / "llm-decide.json").read_text())


def targets(dashboard: dict[str, Any], uid: str) -> list[dict[str, Any]]:
    return [
        t
        for p in dashboard["panels"]
        for t in p.get("targets", [])
        if t["datasource"]["uid"] == uid
    ]


def test_panels_cover_latency_tokens_errors_and_ece(dashboard: dict[str, Any]) -> None:
    titles = " | ".join(p["title"] for p in dashboard["panels"]).lower()
    for needed in ("latency", "tokens", "error rate by error.type", "ece by commit"):
        assert needed in titles
    ids = [p["id"] for p in dashboard["panels"]]
    assert len(ids) == len(set(ids))
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            assert target["datasource"]["uid"] in DATASOURCES


def test_prometheus_queries_use_emitted_metrics_and_labels(
    dashboard: dict[str, Any], emitted: Emitted
) -> None:
    exprs = [t["expr"] for t in targets(dashboard, "prometheus")]
    assert exprs
    for expr in exprs:
        metrics = set(re.findall(r"\b(gen_ai_\w+)\{", expr))
        assert metrics
        assert metrics <= emitted.metrics, metrics - emitted.metrics
        grouped = {
            label.strip()
            for group in re.findall(r"\bby \(([^)]*)\)", expr)
            for label in group.split(",")
        }
        matched = set(re.findall(r"[{,]\s*(\w+)\s*[!=]~?", expr))
        assert (grouped | matched) - PROMQL_WORDS <= emitted.labels
    assert "error_type" in emitted.labels  # the failing request carried error.type


def test_loki_queries_use_emitted_evaluation_attributes(
    dashboard: dict[str, Any], emitted: Emitted
) -> None:
    exprs = [t["expr"] for t in targets(dashboard, "loki")]
    assert exprs
    for expr in exprs:
        keys = set(re.findall(r"\|\s*(\w+)\s*=~?", expr)) | set(re.findall(r"unwrap (\w+)", expr))
        keys |= set(re.findall(r"by \((\w+)\)", expr))
        assert keys <= emitted.log_attributes, keys - emitted.log_attributes
    assert "llm_decide.calibration.ece" in emitted.evaluation_names
    assert any("llm_decide.calibration.ece" in e for e in exprs)


def test_compose_provisions_the_dashboard(root: Path) -> None:
    provisioning = (root / "ops" / "grafana" / "provisioning.yaml").read_text()
    (path,) = re.findall(r"^\s+path: (\S+)$", provisioning, re.MULTILINE)
    compose = (root / "docker-compose.yml").read_text()
    assert f"- ./ops/grafana/dashboards:{path}:ro" in compose
    assert (
        "- ./ops/grafana/provisioning.yaml:/otel-lgtm/grafana/conf/provisioning/dashboards/"
        in compose
    )
    assert f"GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH: {path}/llm-decide.json" in compose
    assert "LLM_DECIDE_LOG_LEVEL: info" in compose
