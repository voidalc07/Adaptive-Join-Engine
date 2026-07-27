"""Inner-join implementations for lists of tuple rows."""

from __future__ import annotations

from collections import defaultdict
from sys import getsizeof
from time import perf_counter_ns
from typing import Any, TypeAlias

Row: TypeAlias = tuple[Any, ...]
Stats: TypeAlias = dict[str, int | float]
JoinResult: TypeAlias = tuple[list[Row], Stats]


def _validate_key_indexes(
    left_key_index: int, right_key_index: int | None
) -> tuple[int, int]:
    if not isinstance(left_key_index, int):
        raise TypeError("left_key_index must be an integer")
    if right_key_index is None:
        right_key_index = left_key_index
    if not isinstance(right_key_index, int):
        raise TypeError("right_key_index must be an integer")
    return left_key_index, right_key_index


def _row_storage_size(rows: list[Row]) -> int:
    """Estimate bytes allocated for a result list and its tuple containers."""
    return getsizeof(rows) + sum(getsizeof(row) for row in rows)


def _hash_table_storage_size(table: dict[Any, list[Row]]) -> int:
    """Estimate bytes allocated for hash-table and bucket containers."""
    return getsizeof(table) + sum(getsizeof(bucket) for bucket in table.values())


def _finish(
    started_ns: int,
    joined_rows: list[Row],
    rows_processed: int,
    workspace_bytes: int = 0,
) -> JoinResult:
    stats: Stats = {
        "rows_processed": rows_processed,
        "elapsed_ms": (perf_counter_ns() - started_ns) / 1_000_000,
        "peak_memory_estimate": _row_storage_size(joined_rows) + workspace_bytes,
    }
    return joined_rows, stats


def nested_loop_join(
    left_rows: list[Row],
    right_rows: list[Row],
    left_key_index: int = 0,
    right_key_index: int | None = None,
) -> JoinResult:
    """Return the inner join produced by comparing every left/right row pair.

    ``rows_processed`` is the number of row-pair comparisons.
    """
    left_key_index, right_key_index = _validate_key_indexes(
        left_key_index, right_key_index
    )
    started_ns = perf_counter_ns()
    joined_rows: list[Row] = []
    comparisons = 0

    for left_row in left_rows:
        left_key = left_row[left_key_index]
        for right_row in right_rows:
            comparisons += 1
            if left_key == right_row[right_key_index]:
                joined_rows.append(left_row + right_row)

    return _finish(started_ns, joined_rows, comparisons)


def hash_join(
    left_rows: list[Row],
    right_rows: list[Row],
    left_key_index: int = 0,
    right_key_index: int | None = None,
) -> JoinResult:
    """Return an inner join using a hash table built from the right rows.

    Join keys must be hashable. ``rows_processed`` counts each input row once.
    """
    left_key_index, right_key_index = _validate_key_indexes(
        left_key_index, right_key_index
    )
    started_ns = perf_counter_ns()
    right_by_key: dict[Any, list[Row]] = defaultdict(list)

    for right_row in right_rows:
        right_by_key[right_row[right_key_index]].append(right_row)

    joined_rows: list[Row] = []
    for left_row in left_rows:
        for right_row in right_by_key.get(left_row[left_key_index], ()):
            joined_rows.append(left_row + right_row)

    workspace_bytes = _hash_table_storage_size(right_by_key)
    return _finish(
        started_ns,
        joined_rows,
        len(left_rows) + len(right_rows),
        workspace_bytes,
    )


def sort_merge_join(
    left_rows: list[Row],
    right_rows: list[Row],
    left_key_index: int = 0,
    right_key_index: int | None = None,
) -> JoinResult:
    """Return an inner join by sorting both inputs and merging equal-key groups.

    Join keys must be mutually orderable. ``rows_processed`` counts each input
    row once; sorting comparisons are represented by ``elapsed_ms``.
    """
    left_key_index, right_key_index = _validate_key_indexes(
        left_key_index, right_key_index
    )
    started_ns = perf_counter_ns()
    sorted_left = sorted(left_rows, key=lambda row: row[left_key_index])
    sorted_right = sorted(right_rows, key=lambda row: row[right_key_index])
    joined_rows: list[Row] = []
    left_position = 0
    right_position = 0

    while left_position < len(sorted_left) and right_position < len(sorted_right):
        left_key = sorted_left[left_position][left_key_index]
        right_key = sorted_right[right_position][right_key_index]

        if left_key < right_key:
            left_position += 1
            continue
        if left_key > right_key:
            right_position += 1
            continue

        left_group_end = left_position + 1
        while (
            left_group_end < len(sorted_left)
            and sorted_left[left_group_end][left_key_index] == left_key
        ):
            left_group_end += 1

        right_group_end = right_position + 1
        while (
            right_group_end < len(sorted_right)
            and sorted_right[right_group_end][right_key_index] == right_key
        ):
            right_group_end += 1

        for left_row in sorted_left[left_position:left_group_end]:
            for right_row in sorted_right[right_position:right_group_end]:
                joined_rows.append(left_row + right_row)

        left_position = left_group_end
        right_position = right_group_end

    workspace_bytes = getsizeof(sorted_left) + getsizeof(sorted_right)
    return _finish(
        started_ns,
        joined_rows,
        len(left_rows) + len(right_rows),
        workspace_bytes,
    )
