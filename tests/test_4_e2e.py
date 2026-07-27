from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from benchmark import run_benchmarks
from demo_data.generate import generate_demo_data


@pytest.fixture(scope="module")
def generated_demo_data(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("querypilot-demo")
    return generate_demo_data(output_dir)


def run_cli(arguments, *, cwd):
    environment = os.environ.copy()
    environment.pop("GEMINI_API_KEY", None)
    return subprocess.run(
        [sys.executable, "-m", "querypilot", *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_runs_end_to_end_with_offline_parser(generated_demo_data):
    customers = generated_demo_data["customers"]
    orders = generated_demo_data["orders"]
    request = (
        f"join {customers} and {orders} on customer_id, low memory, fast"
    )

    completed = run_cli([request], cwd=customers.parent)

    assert completed.returncode == 0, completed.stderr
    assert "Parser: offline-regex" in completed.stdout
    assert any(
        algorithm in completed.stdout
        for algorithm in (
            "nested_loop_join",
            "hash_join",
            "sort_merge_join",
        )
    )
    assert "Reason:" in completed.stdout
    assert "Rows joined: 50000" in completed.stdout


def test_cli_config_flag_bypasses_natural_language(generated_demo_data):
    customers = generated_demo_data["customers"]
    orders = generated_demo_data["orders"]
    config = json.dumps(
        {
            "file_a": str(customers),
            "file_b": str(orders),
            "join_column": "customer_id",
            "memory_budget_mb": 512,
            "optimize_for": "throughput",
        }
    )

    completed = run_cli(["--config", config], cwd=customers.parent)

    assert completed.returncode == 0, completed.stderr
    assert "Parser: explicit-json" in completed.stdout
    assert "Reason:" in completed.stdout


def test_cli_reports_a_missing_join_column_clearly(generated_demo_data):
    customers = generated_demo_data["customers"]
    orders = generated_demo_data["orders"]
    config = json.dumps(
        {
            "file_a": str(customers),
            "file_b": str(orders),
            "join_column": "missing_id",
            "memory_budget_mb": 512,
            "optimize_for": "latency",
        }
    )

    completed = run_cli(["--config", config], cwd=customers.parent)

    assert completed.returncode == 2
    assert "join column 'missing_id' is missing" in completed.stderr


def test_all_benchmark_scenarios_finish_with_a_competitive_planner_pick():
    records = run_benchmarks()

    assert len(records) == 5
    assert {record["scenario"] for record in records} == {
        "small×large",
        "both-sorted",
        "skewed keys",
        "memory-constrained",
        "wrong-cardinality-estimate",
    }
    assert all(record["chosen_within_10_percent"] for record in records)

    wrong_estimate = next(
        record
        for record in records
        if record["scenario"] == "wrong-cardinality-estimate"
    )
    assert wrong_estimate["adaptive_report"]["switched"] is True
    assert wrong_estimate["adaptive_report"]["switch_reason"]
