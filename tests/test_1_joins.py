from collections import Counter

import pytest

from querypilot.joins import hash_join, nested_loop_join, sort_merge_join


JOIN_ALGORITHMS = (nested_loop_join, hash_join, sort_merge_join)


def joined_rows(join_algorithm, left, right, left_key=0, right_key=None):
    rows, _ = join_algorithm(left, right, left_key, right_key)
    return Counter(rows)


def test_all_algorithms_produce_identical_results():
    left = [(3, "Linus"), (1, "Ada"), (2, "Grace")]
    right = [("US", 2), ("UK", 1), ("FI", 3)]

    results = [
        joined_rows(algorithm, left, right, left_key=0, right_key=1)
        for algorithm in JOIN_ALGORITHMS
    ]

    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("join_algorithm", JOIN_ALGORITHMS)
@pytest.mark.parametrize(
    ("left", "right"),
    [
        ([], []),
        ([], [(1, "right")]),
        ([(1, "left")], []),
    ],
)
def test_empty_tables(join_algorithm, left, right):
    rows, stats = join_algorithm(left, right)

    assert rows == []
    assert stats["rows_processed"] >= 0


@pytest.mark.parametrize("join_algorithm", JOIN_ALGORITHMS)
def test_duplicate_keys_produce_every_matching_pair(join_algorithm):
    left = [(1, "left-a"), (1, "left-b")]
    right = [(1, "right-a"), (1, "right-b")]
    expected = Counter(
        [
            (1, "left-a", 1, "right-a"),
            (1, "left-a", 1, "right-b"),
            (1, "left-b", 1, "right-a"),
            (1, "left-b", 1, "right-b"),
        ]
    )

    assert joined_rows(join_algorithm, left, right) == expected


@pytest.mark.parametrize("join_algorithm", JOIN_ALGORITHMS)
def test_no_matching_keys(join_algorithm):
    rows, stats = join_algorithm(
        [(1, "left-a"), (2, "left-b")],
        [(3, "right-a"), (4, "right-b")],
    )

    assert rows == []
    assert stats["peak_memory_estimate"] > 0
