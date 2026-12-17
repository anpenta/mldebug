from typing import Any

import numpy as np
import pytest

from mldebug.preprocessing.normalization import normalize_categorical, normalize_numeric
from mldebug.types import Array


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ([1, 2, 3], [1.0, 2.0, 3.0]),
        ([1.5, 2.5], [1.5, 2.5]),
        ([1, 2.5, 3], [1.0, 2.5, 3.0]),
        (["1", "2", "3"], [1.0, 2.0, 3.0]),
        ([1, "2", 3.5], [1.0, 2.0, 3.5]),
        ([1, None, 3], [1.0, np.nan, 3.0]),  # None should become NaN.
        ([1, float("nan"), 3], [1.0, np.nan, 3.0]),
        ([], []),
    ],
)
def test_numeric_values_are_normalized_to_floats(
    data: list[Any], expected: list[str]
) -> None:
    out = normalize_numeric(data)

    assert np.allclose(out, expected, equal_nan=True)
    assert np.issubdtype(out.dtype, np.floating)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (["a", "b", "c"], ["a", "b", "c"]),
        (["a", None, "b"], ["a", "", "b"]),
        (["a", float("nan"), "b"], ["a", "", "b"]),
        (["a", 1, 2.5], ["a", "1", "2.5"]),
        ([None, float("nan"), None], ["", "", ""]),
        # String-encoded missing values.
        (["a", "nan", "b"], ["a", "", "b"]),
        (["a", "NaN", "b"], ["a", "", "b"]),
        (["a", "None", "b"], ["a", "", "b"]),
        (["a", "none", "b"], ["a", "", "b"]),
        (
            # Mixed type and missing value normalization.
            ["a", "NaN", None, 3],
            ["a", "", "", "3"],
        ),
        ([], []),
    ],
)
def test_categorical_values_are_normalized_and_missing_values_are_filled(
    data: list[Any], expected: list[str]
) -> None:
    out = normalize_categorical(data)

    assert np.array_equal(out, np.array(expected))
    assert out.dtype.type is np.str_


@pytest.mark.parametrize(
    "data",
    [
        np.array([1.0, np.nan, -0.0, 0.0, np.inf, 1e16, 0.1]),
        np.array([3, -2, 0], dtype=np.int64),
        np.array([7, 255], dtype=np.uint8),
        np.array([], dtype=float),
    ],
)
def test_numeric_arrays_normalize_as_their_string_form_would(data: Array) -> None:
    as_strings = data.astype(str).astype(object)

    assert np.array_equal(
        normalize_numeric(data), normalize_numeric(as_strings), equal_nan=True
    )
    assert np.array_equal(
        normalize_categorical(data), normalize_categorical(as_strings)
    )
