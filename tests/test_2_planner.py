from collections import Counter

import pytest

from querypilot.joins import hash_join, nested_loop_join, sort_merge_join
from querypilot.planner import (
    AdaptiveExecutor,
    JoinPlanner,
    PlannerConfig,
    TableStats,
)


def stats(rows, *, sorted=False, size_mb=1.0):
    return TableStats(
        row_count=rows,
        distinct_keys=rows,
        is_sorted=sorted,
        estimated_size_mb=size_mb,
    )


def test_table_stats_are_computed_from_rows():
    table = [(1, "a"), (1, "b"), (3, "c")]

    table_stats = TableStats.from_table(table, key_index=0)

    assert table_stats.row_count == 3
    assert table_stats.distinct_keys == 2
    assert table_stats.is_sorted is True
    assert table_stats.estimated_size_mb > 0


def test_table_stats_detect_unsorted_input():
    assert TableStats.from_table([(2,), (1,)], 0).is_sorted is False


@pytest.mark.parametrize(
    ("stats_a", "stats_b", "budget", "expected"),
    [
        (stats(99), stats(1_000), 10, nested_loop_join),
        (stats(100, sorted=True), stats(200, sorted=True), 10, sort_merge_join),
        (stats(100, size_mb=11), stats(200, size_mb=20), 10, sort_merge_join),
        (stats(100, size_mb=1), stats(200, size_mb=2), 10, hash_join),
    ],
)
def test_planner_decision_rules(stats_a, stats_b, budget, expected):
    algorithm, reason = JoinPlanner.choose(
        stats_a,
        stats_b,
        PlannerConfig(memory_budget_mb=budget, optimize_for="latency"),
    )

    assert algorithm is expected
    assert expected.__name__ in reason


def test_adaptive_executor_finishes_hash_join_without_bad_estimate():
    left = [(1, "a"), (2, "b")]
    right = [(1, "x"), (2, "y"), (3, "z")]

    rows, report = AdaptiveExecutor.execute(
        left,
        right,
        key_index=0,
        config=PlannerConfig(memory_budget_mb=10, optimize_for="throughput"),
        estimated_rows=2,
    )

    assert Counter(rows) == Counter(
        [(1, "a", 1, "x"), (2, "b", 2, "y")]
    )
    assert report["algorithm_started"] == "hash_join"
    assert report["algorithm_finished"] == "hash_join"
    assert report["switched"] is False
    assert report["switch_reason"] is None
    assert report["elapsed_ms"] >= 0


def test_adaptive_executor_switches_and_matches_plain_sort_merge_join():
    left = [(number, f"left-{number}") for number in range(10_000)]
    right = [(number, f"right-{number}") for number in range(10_001)]
    expected_rows, _ = sort_merge_join(left, right, 0, 0)

    rows, report = AdaptiveExecutor.execute(
        left,
        right,
        key_index=0,
        config=PlannerConfig(memory_budget_mb=100),
        estimated_rows=10,
    )

    assert rows == expected_rows
    assert report["algorithm_finished"] == "sort_merge_join"
    assert report["switched"] is True
    assert report["switch_reason"]


def test_adaptive_executor_switches_when_memory_budget_is_breached():
    left = [(1, "a")]
    right = [(1, "b"), (2, "c")]

    rows, report = AdaptiveExecutor.execute(
        left,
        right,
        key_index=0,
        config=PlannerConfig(memory_budget_mb=0),
        estimated_rows=1,
    )

    assert rows == [(1, "a", 1, "b")]
    assert report["algorithm_finished"] == "sort_merge_join"
    assert report["switched"] is True
    assert "memory budget" in report["switch_reason"]


def test_adaptive_executor_preserves_input_column_order_when_building_table_b():
    left = [(1, "left-a"), (2, "left-b"), (3, "left-c")]
    right = [(2, "right")]

    rows, report = AdaptiveExecutor.execute(
        left,
        right,
        key_index=0,
        config=PlannerConfig(memory_budget_mb=10),
        estimated_rows=1,
    )

    assert rows == [(2, "left-b", 2, "right")]
    assert report["switched"] is False
