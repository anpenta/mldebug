import numpy as np
from numpy.typing import ArrayLike

from mldebug.types import Array

from .shared import (
    compute_present_mask,
    is_numeric_dtype,
    is_numeric_vector,
    normalize_str_array,
)


def compute_numeric_ratio(values: ArrayLike) -> float:
    """Compute the proportion of numeric values.

    Any missing-like values are ignored.
    """
    present = _drop_missing_values(values)

    if len(present) == 0:
        return 0.0

    if is_numeric_dtype(values):
        return 1.0

    return float(is_numeric_vector(present).mean())


def compute_unique_ratio(values: ArrayLike) -> float:
    """Compute the proportion of unique values.

    Any missing-like values are ignored.
    """
    present = _drop_missing_values(values)

    if len(present) == 0:
        return 0.0

    if present.dtype.kind == "f":
        # Compare bit patterns so that 0.0 and -0.0 stay distinct, as they are in
        # string form.
        present = present.view(np.int64)

    return float(len(np.unique(present)) / len(present))


def _drop_missing_values(values: ArrayLike) -> Array:
    if not is_numeric_dtype(values):
        arr = normalize_str_array(values)
        return arr[compute_present_mask(arr)]

    numeric = np.asarray(values)

    if numeric.dtype.kind == "f":
        # NaN is missing-like.
        return numeric[~np.isnan(numeric)]

    return numeric
