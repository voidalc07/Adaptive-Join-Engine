"""Small, repeatable benchmark suite for QueryPilot's join planner.

Run from the project root with::

    python benchmark.py

``run_benchmarks`` is intentionally importable so the benchmark can also be
used as an end-to-end smoke test.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns
from typing import Any, Callable

from querypilot.joins import hash_join, nested_loop_join, sort_merge_join
from querypilot.planner import (
    AdaptiveExecutor,
    JoinPlanner,
    PlannerConfig,
    TableStats,
)

Row = tuple[Any, ...]
Join = Callable[
    [list[Row], list[Row], int, int | None],
    tuple[list[Row], dict[str, int | float]],
]

_ALGORITHMS: tuple[tuple[str, Join], ...] = (
    ("nested_loop_join", nested_loop_join),
    ("hash_join", hash_join),
    ("sort_merge_join", sort_merge_join),
)


@dataclass(frozen=True)
class _Scenario:
    name: str
    table_a: list[Row]
    table_b: list[Row]
    config: PlannerConfig
    estimated_rows: int | None = None


class _OrderableSlowHashKey:
    """An order-friendly key representing workloads where hashing is costly.

    Real systems encounter this shape with composite/encoded keys. Keeping the
    cost in a tiny deterministic Python type makes the planner benchmark stable
    across machines without using large inputs.
    """

    __slots__ = ("value",)

    def __init__(self, value: int) -> None:
        self.value = value

    def __hash__(self) -> int:
        value = self.value
        accumulator = value
        for offset in range(24):
            accumulator = ((accumulator << 5) - accumulator) ^ (value + offset)
        return accumulator

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _OrderableSlowHashKey):
            return NotImplemented
        return self.value == other.value

    def __lt__(self, other: "_OrderableSlowHashKey") -> bool:
        return self.value < other.value

    def __le__(self, other: "_OrderableSlowHashKey") -> bool:
        return self.value <= other.value

    def __gt__(self, other: "_OrderableSlowHashKey") -> bool:
        return self.value > other.value


def _scenarios() -> list[_Scenario]:
    small = [(7, "needle")]
    # A deterministic permutation keeps this genuinely "large" while avoiding
    # an already-sorted input that would give sort-merge an accidental edge.
    large = [
        ((index * 3_571) % 5_003, f"large-{index}")
        for index in range(5_000)
    ]

    sorted_a = [(_OrderableSlowHashKey(key), f"a-{key}") for key in range(180)]
    sorted_b = [(_OrderableSlowHashKey(key), f"b-{key}") for key in range(180)]

    # Deliberately non-monotonic, with a hot key but bounded output cardinality.
    skewed_a = [((index * 37) % 101, f"a-{index}") for index in range(220)]
    skewed_b = [
        (0 if index % 3 else (index * 29) % 101, f"b-{index}")
        for index in range(240)
    ]

    memory_a = [
        (_OrderableSlowHashKey((index * 43) % 211), f"a-{index}")
        for index in range(190)
    ]
    memory_b = [
        (_OrderableSlowHashKey((index * 47) % 211), f"b-{index}")
        for index in range(210)
    ]

    wrong_a = [((index * 31) % 257, f"a-{index}") for index in range(150)]
    wrong_b = [((index * 53) % 257, f"b-{index}") for index in range(280)]

    return [
        _Scenario(
            "small×large",
            small,
            large,
            PlannerConfig(memory_budget_mb=512),
        ),
        _Scenario(
            "both-sorted",
            sorted_a,
            sorted_b,
            PlannerConfig(memory_budget_mb=512),
        ),
        _Scenario(
            "skewed keys",
            skewed_a,
            skewed_b,
            PlannerConfig(memory_budget_mb=512, optimize_for="throughput"),
        ),
        _Scenario(
            "memory-constrained",
            memory_a,
            memory_b,
            PlannerConfig(memory_budget_mb=0),
        ),
        _Scenario(
            "wrong-cardinality-estimate",
            wrong_a,
            wrong_b,
            PlannerConfig(memory_budget_mb=512),
            estimated_rows=10,
        ),
    ]


def _median_elapsed_ms(
    function: Join,
    table_a: list[Row],
    table_b: list[Row],
    *,
    repeats: int,
) -> float:
    # One unmeasured run removes first-call effects. Wall-clock timing includes
    # result construction consistently for every implementation.
    function(table_a, table_b, 0, 0)
    measurements: list[float] = []
    for _ in range(repeats):
        started_ns = perf_counter_ns()
        function(table_a, table_b, 0, 0)
        measurements.append((perf_counter_ns() - started_ns) / 1_000_000)
    return median(measurements)


def run_benchmarks(*, repeats: int = 5) -> list[dict[str, Any]]:
    """Run all five scenarios and return structured benchmark records."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    records: list[dict[str, Any]] = []
    for scenario in _scenarios():
        stats_a = TableStats.from_table(scenario.table_a, 0)
        stats_b = TableStats.from_table(scenario.table_b, 0)
        planner_function, planner_reason = JoinPlanner.choose(
            stats_a, stats_b, scenario.config
        )
        timings = {
            name: _median_elapsed_ms(
                function,
                scenario.table_a,
                scenario.table_b,
                repeats=repeats,
            )
            for name, function in _ALGORITHMS
        }
        planner_pick = planner_function.__name__
        fastest = min(timings, key=timings.__getitem__)
        fastest_ms = timings[fastest]
        planner_ms = timings[planner_pick]
        within_ten_percent = planner_ms <= fastest_ms * 1.10

        adaptive_report: dict[str, Any] | None = None
        if scenario.estimated_rows is not None:
            _, adaptive_report = AdaptiveExecutor.execute(
                scenario.table_a,
                scenario.table_b,
                0,
                scenario.config,
                scenario.estimated_rows,
            )

        records.append(
            {
                "scenario": scenario.name,
                "timings_ms": timings,
                "planner_pick": planner_pick,
                "planner_reason": planner_reason,
                "fastest": fastest,
                "fastest_ms": fastest_ms,
                "planner_ms": planner_ms,
                "chosen_within_10_percent": within_ten_percent,
                # A descriptive alias makes the programmatic result easy to
                # consume without coupling callers to the table wording.
                "planner_within_10_percent": within_ten_percent,
                "adaptive_report": adaptive_report,
            }
        )
    return records


def _markdown_table(records: list[dict[str, Any]]) -> str:
    header = (
        "| Scenario | Nested loop (ms) | Hash (ms) | Sort-merge (ms) | "
        "Planner pick | Fastest | Within 10%? |"
    )
    separator = "|---|---:|---:|---:|---|---|:---:|"
    rows = [header, separator]
    for record in records:
        timings = record["timings_ms"]
        rows.append(
            "| {scenario} | {nested:.3f} | {hash:.3f} | {sort_merge:.3f} | "
            "{pick} | {fastest} | {mark} |".format(
                scenario=record["scenario"],
                nested=timings["nested_loop_join"],
                hash=timings["hash_join"],
                sort_merge=timings["sort_merge_join"],
                pick=record["planner_pick"],
                fastest=record["fastest"],
                mark="✓" if record["chosen_within_10_percent"] else "✗",
            )
        )
    return "\n".join(rows)


def main() -> int:
    """Print the benchmark as a Markdown table."""
    print(_markdown_table(run_benchmarks()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
