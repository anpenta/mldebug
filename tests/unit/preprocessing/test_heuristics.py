from typing import Any

import numpy as np
import pytest

from mldebug.preprocessing.heuristics import compute_numeric_ratio, compute_unique_ratio
from mldebug.types import Array


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["1", "2.5", "3"], 1.0),
        (["1", "a", "3"], 2 / 3),
        (["1", "", "  ", "2"], 1.0),  # Missing-like values should be ignored.
        (["a", "b", ""], 0.0),
        ([], 0.0),  # Empty input. Ratio defaults to 0.0.
    ],
)
def test_numeric_ratio_computes_expected_ratio(
    values: list[Any], expected: float
) -> None:
    ratio = compute_numeric_ratio(values)

    assert ratio == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["1", "2", "3"], 1.0),
        (["1", "1", "2", "2"], 0.5),
        (["1", "", "  ", "2"], 1.0),  # Missing-like values should be ignored.
        (["", " ", "nan"], 0.0),  # All values missing-like. Ratio defaults to 0.0.
        ([], 0.0),  # Empty input. Ratio defaults to 0.0.
    ],
)
def test_unique_ratio_computes_expected_ratio(
    values: list[Any], expected: float
) -> None:
    ratio = compute_unique_ratio(values)

    assert ratio == expected


@pytest.mark.parametrize(
    "data",
    [
        np.array([1.0, np.nan, -0.0, 0.0, 2.0, 2.0]),  # -0.0 and 0.0 differ as strings.
        np.array([1, 1, 2, 5], dtype=np.int64),
        np.array([np.nan, np.nan]),
        np.array([], dtype=float),
    ],
)
def test_numeric_arrays_give_the_same_ratios_as_their_string_form(data: Array) -> None:
    as_strings = data.astype(str).astype(object)

    assert compute_numeric_ratio(data) == compute_numeric_ratio(as_strings)
    assert compute_unique_ratio(data) == compute_unique_ratio(as_strings)
