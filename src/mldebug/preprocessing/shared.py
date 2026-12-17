from itertools import product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

_MISSING_VALUES = ("", "nan", "none", "null")

_MISSING_SPELLINGS = tuple(
    "".join(chars)
    for token in _MISSING_VALUES
    for chars in product(*({c.lower(), c.upper()} for c in token))
)


def normalize_str_array(values: ArrayLike) -> NDArray[np.str_]:
    arr = np.asarray(values, dtype=str)
    if is_numeric_dtype(values):
        # Numbers render without surrounding whitespace.
        return arr
    return np.strings.strip(arr)


def is_numeric_dtype(values: ArrayLike) -> bool:
    dtype = getattr(values, "dtype", None)
    return isinstance(dtype, np.dtype) and (dtype.kind in "iu" or dtype == np.float64)


def compute_present_mask(arr: NDArray[np.str_]) -> NDArray[np.bool_]:
    return ~np.isin(arr, _MISSING_SPELLINGS)


def is_numeric_vector(arr: NDArray[np.str_]) -> NDArray[np.bool_]:
    try:
        arr.astype(float)
        return np.ones(arr.shape, dtype=bool)
    except ValueError:
        # Parse each distinct value once instead of every element.
        uniques, inverse = np.unique(arr, return_inverse=True)
        floatable = np.fromiter(
            (_is_floatable_scalar(x) for x in uniques),
            dtype=bool,
            count=len(uniques),
        )
        return floatable[inverse.reshape(arr.shape)]


def _is_floatable_scalar(x: Any) -> bool:  # noqa: ANN401 # Need to keep this broad to catch everything.
    try:
        float(x)
    except (TypeError, ValueError):
        return False
    else:
        return True
