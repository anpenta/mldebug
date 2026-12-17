import numpy as np
from numpy.typing import ArrayLike, NDArray

from .shared import (
    compute_present_mask,
    is_numeric_dtype,
    is_numeric_vector,
    normalize_str_array,
)


def normalize_numeric(values: ArrayLike) -> NDArray[np.floating]:
    """Normalize values into a numeric NumPy array.

    Non-numeric values are converted to NaN.
    """
    if is_numeric_dtype(values):
        return np.asarray(values).astype(float)

    arr = normalize_str_array(values)

    out = np.full(arr.shape, np.nan, dtype=float)

    valid = is_numeric_vector(arr)

    if valid.any():
        out[valid] = arr[valid].astype(float)

    return out


def normalize_categorical(values: ArrayLike) -> NDArray[np.str_]:
    """Normalize values into a categorical NumPy array.

    Missing-like values are converted to empty strings.
    """
    arr = normalize_str_array(values)

    if not is_numeric_dtype(values):
        arr[~compute_present_mask(arr)] = ""
    elif (numeric := np.asarray(values)).dtype.kind == "f":
        # NaN is the only number whose string form is missing-like.
        arr[np.isnan(numeric)] = ""

    return arr
