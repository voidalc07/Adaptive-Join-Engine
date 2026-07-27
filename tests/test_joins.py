from collections import Counter

import pytest

from querypilot.joins import hash_join, nested_loop_join, sort_merge_join


JOIN_FUNCTIONS = (nested_loop_join, hash_join, sort_merge_join)


@pytest.fixture
def sample_rows():
    left = [(1, "Ada"), (2, "Grace"), (2, "Linus"), (4, "Edsger")]
    right = [("UK", 1), ("US", 2), ("FI", 2), ("NL", 3)]
    expected = [
        (1, "Ada", "UK", 1),
        (2, "Grace", "US", 2),
        (2, "Grace", "FI", 2),
        (2, "Linus", "US", 2),
        (2, "Linus", "FI", 2),
    ]
    return left, right, expected


@pytest.mark.parametrize("join_function", JOIN_FUNCTIONS)
def test_inner_join_with_duplicate_keys(join_function, sample_rows):
    left, right, expected = sample_rows

    rows, stats = join_function(left, right, 0, 1)

    assert Counter(rows) == Counter(expected)
    assert set(stats) == {
        "rows_processed",
        "elapsed_ms",
        "peak_memory_estimate",
    }
    assert stats["rows_processed"] >= 0
    assert stats["elapsed_ms"] >= 0
    assert stats["peak_memory_estimate"] > 0


@pytest.mark.parametrize("join_function", JOIN_FUNCTIONS)
def test_right_key_defaults_to_left_key(join_function):
    rows, _ = join_function([(1, "left"), (3, "only-left")], [(1, "right")], 0)

    assert rows == [(1, "left", 1, "right")]


@pytest.mark.parametrize("join_function", JOIN_FUNCTIONS)
def test_empty_inputs(join_function):
    rows, stats = join_function([], [])

    assert rows == []
    assert stats["rows_processed"] == 0


@pytest.mark.parametrize("join_function", JOIN_FUNCTIONS)
def test_negative_key_indexes(join_function):
    rows, _ = join_function([("left", 7)], [("right", 7)], -1)

    assert rows == [("left", 7, "right", 7)]


@pytest.mark.parametrize("join_function", JOIN_FUNCTIONS)
def test_invalid_key_index_type(join_function):
    with pytest.raises(TypeError, match="left_key_index"):
        join_function([], [], "0")
