from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mldebug.domain.issue import Issue, Severity
from mldebug.runtime.feature_context import FeatureContext


@dataclass(frozen=True, slots=True)
class CategoricalPSICheck:
    """Detect categorical distribution drift using Population Stability Index (PSI).

    This check compares the distribution of categorical values between reference and
    current data using PSI. An issue is reported when the PSI value exceeds both the
    configured threshold and the PSI that sampling noise alone is likely to produce.

    Parameters
    ----------
    threshold : float, default=0.2
        Minimum PSI value reported as drift.

    alpha : float, default=0.05
        Probability that two samples from the same distribution exceed the noise
        threshold. The noise threshold grows with the number of categories and shrinks
        as the samples grow.

    smoothing : float, default=0.5
        Count added to every category on both sides, so that categories seen on only
        one side give a finite PSI.

    """

    threshold: float = 0.2
    alpha: float = 0.05
    smoothing: float = 0.5

    def __call__(self, context: FeatureContext) -> Issue | None:
        """Run PSI drift detection for categorical features.

        Parameters
        ----------
        context : FeatureContext
            Execution context for the feature check.

        Returns
        -------
        Issue | None
            Issue if PSI exceeds threshold, otherwise None.

        """
        reference = context.reference
        current = context.current
        feature = context.feature

        ref_counts, cur_counts = _count_categories(reference, current)

        psi = self._compute_psi_from_counts(ref_counts, cur_counts)
        threshold = max(
            self.threshold,
            _compute_noise_threshold(
                n_categories=len(ref_counts),
                n_reference=len(reference),
                n_current=len(current),
                alpha=self.alpha,
            ),
        )

        if psi > threshold:
            return Issue(
                name="psi_drift",
                metric="psi",
                severity=Severity.WARNING,
                message=f"{feature}: PSI drift detected ({psi:.4f})",
                feature=feature,
                value=psi,
                threshold=threshold,
            )

        return None

    def _compute_psi(
        self, reference: NDArray[np.str_], current: NDArray[np.str_]
    ) -> float:
        return self._compute_psi_from_counts(*_count_categories(reference, current))

    def _compute_psi_from_counts(
        self, ref_counts: NDArray[np.int_], cur_counts: NDArray[np.int_]
    ) -> float:
        p = _smooth(ref_counts, self.smoothing)
        q = _smooth(cur_counts, self.smoothing)

        return float(np.sum((p - q) * np.log(p / q)))


def _count_categories(
    reference: NDArray[np.str_], current: NDArray[np.str_]
) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    # Build shared category space (union of all categories).
    _, encoded = np.unique(np.concatenate([reference, current]), return_inverse=True)

    n_categories = encoded.max() + 1
    ref_counts = np.bincount(encoded[: len(reference)], minlength=n_categories)
    cur_counts = np.bincount(encoded[len(reference) :], minlength=n_categories)

    return ref_counts, cur_counts


def _smooth(counts: NDArray[np.int_], smoothing: float) -> NDArray[np.floating]:
    return (counts + smoothing) / (counts.sum() + smoothing * len(counts))


def _compute_noise_threshold(
    n_categories: int, n_reference: int, n_current: int, alpha: float
) -> float:
    # With no drift, PSI is approximately (1/n + 1/m) times a chi-squared variable
    # with one degree of freedom less than the number of categories.
    if n_categories < 2:
        return 0.0

    # Imported here because scipy.stats dominates the package import time.
    from scipy.stats import chi2

    scale = 1 / n_reference + 1 / n_current
    return float(scale * chi2.ppf(1 - alpha, n_categories - 1))
