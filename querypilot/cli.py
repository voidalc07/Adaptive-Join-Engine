"""Command-line entry point for QueryPilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from .joins import hash_join
from .nl_interface import (
    _validate_request,
    get_last_parser_used,
    parse_request,
)
from .planner import AdaptiveExecutor, JoinPlanner, PlannerConfig, TableStats

Row = tuple[str, ...]


class CLIError(Exception):
    """An expected, user-facing command-line error."""


def _load_explicit_config(value: str) -> dict[str, str | float]:
    candidate_path = Path(value)
    try:
        if candidate_path.is_file():
            raw_config = candidate_path.read_text(encoding="utf-8")
        else:
            raw_config = value
        return _validate_request(json.loads(raw_config))
    except OSError as error:
        raise CLIError(f"could not read config: {error}") from error
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise CLIError(f"invalid JSON config: {error}") from error


def _load_csv(path_value: str, join_column: str) -> tuple[list[Row], int]:
    path = Path(path_value).expanduser()
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.reader(csv_file)
            try:
                header = next(reader)
            except StopIteration as error:
                raise CLIError(f"CSV file is empty: {path}") from error

            normalized_header = [column.strip() for column in header]
            try:
                key_index = normalized_header.index(join_column)
            except ValueError as error:
                available = ", ".join(normalized_header) or "(no columns)"
                raise CLIError(
                    f"join column {join_column!r} is missing from {path}; "
                    f"available columns: {available}"
                ) from error

            rows: list[Row] = []
            for line_number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise CLIError(
                        f"{path}:{line_number} has {len(row)} columns; "
                        f"expected {len(header)}"
                    )
                rows.append(tuple(row))
    except FileNotFoundError as error:
        raise CLIError(f"CSV file not found: {path}") from error
    except PermissionError as error:
        raise CLIError(f"cannot read CSV file: {path}") from error
    except csv.Error as error:
        raise CLIError(f"invalid CSV in {path}: {error}") from error

    return rows, key_index


def _move_key_to_front(rows: list[Row], key_index: int) -> list[Row]:
    if key_index == 0:
        return rows
    return [
        (row[key_index],) + row[:key_index] + row[key_index + 1 :]
        for row in rows
    ]


def run_request(
    request: dict[str, str | float],
    parser_used: str,
) -> dict[str, Any]:
    """Load, plan, and execute one structured join request."""
    join_column = str(request["join_column"])
    table_a, key_index_a = _load_csv(str(request["file_a"]), join_column)
    table_b, key_index_b = _load_csv(str(request["file_b"]), join_column)
    table_a = _move_key_to_front(table_a, key_index_a)
    table_b = _move_key_to_front(table_b, key_index_b)

    stats_a = TableStats.from_table(table_a, key_index=0)
    stats_b = TableStats.from_table(table_b, key_index=0)
    config = PlannerConfig(
        memory_budget_mb=float(request["memory_budget_mb"]),
        optimize_for=str(request["optimize_for"]),
    )
    chosen_algorithm, planner_reason = JoinPlanner.choose(
        stats_a,
        stats_b,
        config,
    )

    if chosen_algorithm is hash_join:
        joined_rows, execution_report = AdaptiveExecutor.execute(
            table_a,
            table_b,
            key_index=0,
            config=config,
            estimated_rows=min(stats_a.row_count, stats_b.row_count),
        )
    else:
        joined_rows, join_stats = chosen_algorithm(table_a, table_b, 0, 0)
        execution_report = {
            "algorithm_started": chosen_algorithm.__name__,
            "algorithm_finished": chosen_algorithm.__name__,
            "switched": False,
            "switch_reason": None,
            "elapsed_ms": join_stats["elapsed_ms"],
        }

    return {
        "parser_used": parser_used,
        "chosen_algorithm": chosen_algorithm.__name__,
        "planner_reason": planner_reason,
        "rows_joined": len(joined_rows),
        "execution_report": execution_report,
    }


def _print_summary(summary: dict[str, Any]) -> None:
    report = summary["execution_report"]
    print(f"Parser: {summary['parser_used']}")
    print(f"Chosen algorithm: {summary['chosen_algorithm']}")
    print(f"Reason: {summary['planner_reason']}")
    print(f"Adaptive switch: {'yes' if report['switched'] else 'no'}")
    print(f"Switch reason: {report['switch_reason'] or 'none'}")
    print(f"Rows joined: {summary['rows_joined']}")
    print(f"Elapsed_ms: {report['elapsed_ms']:.3f}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m querypilot",
        description="Plan and execute a CSV inner join.",
    )
    parser.add_argument(
        "request",
        nargs="?",
        help="natural-language join request",
    )
    parser.add_argument(
        "--config",
        metavar="JSON_OR_PATH",
        help="explicit JSON object or path to a JSON file; bypasses NL parsing",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    arguments = parser.parse_args(argv)

    if bool(arguments.request) == bool(arguments.config):
        parser.error("provide exactly one natural-language request or --config")

    try:
        if arguments.config:
            request = _load_explicit_config(arguments.config)
            parser_used = "explicit-json"
        else:
            request = parse_request(arguments.request)
            parser_used = get_last_parser_used()

        summary = run_request(request, parser_used)
        _print_summary(summary)
        return 0
    except CLIError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
