"""Planning and adaptive execution for QueryPilot joins."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from sys import getsizeof
from time import perf_counter_ns
from typing import Any, Literal

from .joins import hash_join, nested_loop_join, sort_merge_join

Row = tuple[Any, ...]
JoinFunction = Callable[
    [list[Row], list[Row], int, int | None],
    tuple[list[Row], dict[str, int | float]],
]

_BYTES_PER_MB = 1024 * 1024
_DEFAULT_SAMPLE_SIZE = 1_000


def _deep_size(value: Any, seen: set[int] | None = None) -> int:
    """Return a recursive size estimate without double-counting shared objects."""
    if seen is None:
        seen = set()

    value_id = id(value)
    if value_id in seen:
        return 0
    seen.add(value_id)

    size = getsizeof(value)
    if isinstance(value, dict):
        size += sum(
            _deep_size(key, seen) + _deep_size(item, seen)
            for key, item in value.items()
        )
    elif isinstance(value, (list, tuple, set, frozenset)):
        size += sum(_deep_size(item, seen) for item in value)
    return size


def _sample_rows(table: list[Row], sample_size: int) -> list[Row]:
    if sample_size <= 0:
        raise ValueError("sample_size must be greater than zero")
    if len(table) <= sample_size:
        return table[:]
    if sample_size == 1:
        return [table[0]]

    last_index = len(table) - 1
    return [
        table[(sample_position * last_index) // (sample_size - 1)]
        for sample_position in range(sample_size)
    ]


@dataclass(frozen=True)
class TableStats:
    """Sample-derived facts used by the join planner."""

    row_count: int
    distinct_keys: int
    is_sorted: bool
    estimated_size_mb: float

    @classmethod
    def from_table(
        cls,
        table: list[Row],
        key_index: int,
        sample_size: int = _DEFAULT_SAMPLE_SIZE,
    ) -> "TableStats":
        """Estimate table statistics from an evenly distributed row sample."""
        if not isinstance(key_index, int):
            raise TypeError("key_index must be an integer")

        row_count = len(table)
        if row_count == 0:
            return cls(
                row_count=0,
                distinct_keys=0,
                is_sorted=True,
                estimated_size_mb=0.0,
            )

        sample = _sample_rows(table, sample_size)
        keys = [row[key_index] for row in sample]
        sampled_distinct = len(set(keys))
        distinct_keys = min(
            row_count,
            max(sampled_distinct, round(sampled_distinct / len(sample) * row_count)),
        )
        is_sorted = all(
            previous_key <= current_key
            for previous_key, current_key in zip(keys, keys[1:])
        )
        average_row_bytes = sum(_deep_size(row) for row in sample) / len(sample)
        estimated_bytes = getsizeof(table) + average_row_bytes * row_count

        return cls(
            row_count=row_count,
            distinct_keys=distinct_keys,
            is_sorted=is_sorted,
            estimated_size_mb=estimated_bytes / _BYTES_PER_MB,
        )

    compute = from_table


@dataclass(frozen=True)
class PlannerConfig:
    """Controls memory constraints and the planner's optimization objective."""

    memory_budget_mb: float
    optimize_for: Literal["latency", "throughput"] = "latency"

    def __post_init__(self) -> None:
        if self.memory_budget_mb < 0:
            raise ValueError("memory_budget_mb must be non-negative")
        if self.optimize_for not in ("latency", "throughput"):
            raise ValueError("optimize_for must be 'latency' or 'throughput'")


class JoinPlanner:
    """Choose a join implementation from table statistics."""

    @staticmethod
    def choose(
        stats_a: TableStats,
        stats_b: TableStats,
        config: PlannerConfig,
    ) -> tuple[JoinFunction, str]:
        if stats_a.row_count < 100 or stats_b.row_count < 100:
            smaller_count = min(stats_a.row_count, stats_b.row_count)
            return (
                nested_loop_join,
                "Selected nested_loop_join because the smaller input has "
                f"{smaller_count} rows, below the 100-row threshold.",
            )

        if stats_a.is_sorted and stats_b.is_sorted:
            return (
                sort_merge_join,
                "Selected sort_merge_join because both inputs are already sorted "
                "on their join columns.",
            )

        smaller = min(
            (stats_a, stats_b),
            key=lambda stats: (stats.row_count, stats.estimated_size_mb),
        )
        if smaller.estimated_size_mb > config.memory_budget_mb:
            return (
                sort_merge_join,
                "Selected sort_merge_join because the smaller input is estimated "
                f"at {smaller.estimated_size_mb:.3f} MB, exceeding the "
                f"{config.memory_budget_mb:.3f} MB memory budget.",
            )

        return (
            hash_join,
            "Selected hash_join because the smaller input fits within the "
            f"{config.memory_budget_mb:.3f} MB memory budget while optimizing "
            f"for {config.optimize_for}.",
        )


class AdaptiveExecutor:
    """Run a hash join and switch to sort-merge if its assumptions fail."""

    @staticmethod
    def execute(
        table_a: list[Row],
        table_b: list[Row],
        key_index: int,
        config: PlannerConfig,
        estimated_rows: int,
    ) -> tuple[list[Row], dict[str, str | bool | float | None]]:
        if not isinstance(key_index, int):
            raise TypeError("key_index must be an integer")
        if not isinstance(estimated_rows, int):
            raise TypeError("estimated_rows must be an integer")
        if estimated_rows < 0:
            raise ValueError("estimated_rows must be non-negative")

        started_ns = perf_counter_ns()
        build_is_a = len(table_a) <= len(table_b)
        build_table = table_a if build_is_a else table_b
        probe_table = table_b if build_is_a else table_a
        hash_table: dict[Any, list[Row]] = defaultdict(list)
        build_rows_bytes = 0
        bucket_bytes = 0
        switch_reason: str | None = None

        for actual_build_rows, row in enumerate(build_table, start=1):
            key = row[key_index]
            is_new_bucket = key not in hash_table
            bucket = hash_table[key]
            if is_new_bucket:
                bucket_bytes += getsizeof(bucket)
            bucket_size_before = getsizeof(bucket)
            bucket.append(row)
            bucket_bytes += getsizeof(bucket) - bucket_size_before
            build_rows_bytes += _deep_size(row)

            if actual_build_rows > estimated_rows * 10:
                switch_reason = (
                    "Actual build-side row count exceeded the estimate by more "
                    f"than 10x ({actual_build_rows} observed vs "
                    f"{estimated_rows} estimated)."
                )
                break

            memory_used_mb = (
                getsizeof(hash_table) + bucket_bytes + build_rows_bytes
            ) / _BYTES_PER_MB
            if memory_used_mb > config.memory_budget_mb:
                switch_reason = (
                    "Hash build exceeded the memory budget "
                    f"({memory_used_mb:.3f} MB used vs "
                    f"{config.memory_budget_mb:.3f} MB available)."
                )
                break

        if switch_reason is not None:
            joined_rows, _ = sort_merge_join(
                table_a,
                table_b,
                key_index,
                key_index,
            )
            algorithm_finished = "sort_merge_join"
        else:
            joined_rows = []
            for probe_row in probe_table:
                for build_row in hash_table.get(probe_row[key_index], ()):
                    if build_is_a:
                        joined_rows.append(build_row + probe_row)
                    else:
                        joined_rows.append(probe_row + build_row)
            algorithm_finished = "hash_join"

        report: dict[str, str | bool | float | None] = {
            "algorithm_started": "hash_join",
            "algorithm_finished": algorithm_finished,
            "switched": switch_reason is not None,
            "switch_reason": switch_reason,
            "elapsed_ms": (perf_counter_ns() - started_ns) / 1_000_000,
        }
        return joined_rows, report
