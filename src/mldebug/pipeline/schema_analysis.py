from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from mldebug.domain.feature_type import FeatureType
from mldebug.domain.issue import Issue, Severity
from mldebug.preprocessing.heuristics import compute_numeric_ratio
from mldebug.preprocessing.shared import is_numeric_dtype


def analyze_schema(
    schema: Mapping[str, FeatureType],
    reference: Mapping[str, ArrayLike],
    current: Mapping[str, ArrayLike],
) -> list[Issue]:
    """Analyze schema consistency against reference and current datasets.

    Performs schema validation and detects mismatches between the provided schema and
    observed features in the datasets, including missing or unexpected features and
    feature type inconsistencies.

    Parameters
    ----------
    schema : Mapping[str, FeatureType]
        Feature-to-type mapping defining expected dataset structure.

    reference : Mapping[str, ArrayLike]
        Reference dataset keyed by feature name.

    current : Mapping[str, ArrayLike]
        Current dataset keyed by feature name.

    Returns
    -------
    list[Issue]
        Schema-related issues detected during validation and comparison.

    """
    if not schema:
        return [_create_empty_schema_issue()]

    schema_keys = set(schema)
    reference_keys = set(reference)
    current_keys = set(current)

    issues: list[Issue] = []

    issues.extend(
        _detect_missing_features(
            schema_keys=schema_keys, data_keys=reference_keys, side="reference"
        )
    )
    issues.extend(
        _detect_missing_features(
            schema_keys=schema_keys, data_keys=current_keys, side="current"
        )
    )

    issues.extend(
        _detect_unexpected_features(
            schema_keys=schema_keys, data_keys=reference_keys, side="reference"
        )
    )
    issues.extend(
        _detect_unexpected_features(
            schema_keys=schema_keys, data_keys=current_keys, side="current"
        )
    )

    issues.extend(
        _detect_type_mismatches(schema=schema, reference=reference, current=current)
    )

    return issues


def _create_empty_schema_issue() -> Issue:
    return Issue(
        name="empty_schema",
        metric="schema",
        severity=Severity.CRITICAL,
        message="schema is empty",
    )


def _detect_missing_features(
    schema_keys: set[str], data_keys: set[str], side: str
) -> list[Issue]:
    return [
        Issue(
            name=f"missing_feature_{side}",
            metric="schema",
            severity=Severity.CRITICAL,
            message=f"{feature}: missing in {side} data",
            feature=feature,
        )
        for feature in schema_keys - data_keys
    ]


def _detect_unexpected_features(
    schema_keys: set[str], data_keys: set[str], side: str
) -> list[Issue]:
    return [
        Issue(
            name=f"unexpected_feature_{side}",
            metric="schema",
            severity=Severity.CRITICAL,
            message=f"{feature}: present in {side} but not in schema",
            feature=feature,
        )
        for feature in data_keys - schema_keys
    ]


def _detect_type_mismatches(
    schema: Mapping[str, FeatureType],
    reference: Mapping[str, ArrayLike],
    current: Mapping[str, ArrayLike],
) -> list[Issue]:
    issues: list[Issue] = []

    for feature, declared_type in schema.items():
        ref = reference.get(feature)
        cur = current.get(feature)

        if ref is None or cur is None:
            continue

        if _contradicts(declared_type, _combine(ref, cur)):
            issues.append(
                Issue(
                    name="feature_type_mismatch",
                    metric="schema",
                    severity=Severity.CRITICAL,
                    message=(
                        f"{feature}: declared {declared_type.value.lower()} "
                        f"but observed values do not conform to this type"
                    ),
                    feature=feature,
                )
            )

    return issues


def _contradicts(declared_type: FeatureType, values: ArrayLike) -> bool:
    # A declared numeric feature must actually hold numbers. How many distinct values
    # it has says nothing against that, so the uniqueness heuristic is not used here.
    if declared_type == FeatureType.NUMERIC:
        return compute_numeric_ratio(values) < 0.95

    # Any values can be treated as categories.
    return False


def _combine(reference: ArrayLike, current: ArrayLike) -> ArrayLike:
    # Keep matching numeric dtypes numeric so the type check can skip string conversion.
    if is_numeric_dtype(reference) and is_numeric_dtype(current):
        ref, cur = np.asarray(reference), np.asarray(current)
        if ref.dtype == cur.dtype:
            return np.concatenate([ref, cur])

    return np.concatenate(
        [np.asarray(reference, dtype=object), np.asarray(current, dtype=object)]
    )
