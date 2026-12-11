"""W3 teaching implementation for 03.05 — Gaussian Naive Bayes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as _np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[_np.float64]
LabelArray = NDArray[_np.int64]


@dataclass(frozen=True, slots=True)
class GaussianNBParameters:
    """Fitted Gaussian Naive Bayes parameters."""

    classes: LabelArray
    class_prior: FloatArray
    means: FloatArray
    variances: FloatArray


def _as_float64_array(name: str, values: ArrayLike) -> FloatArray:
    raw = _np.asarray(values)
    if _np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real values")
    return _np.asarray(raw, dtype=_np.float64)


def _validate_training_data(X_value: ArrayLike, y_value: ArrayLike) -> tuple[FloatArray, LabelArray]:
    X = _as_float64_array("X", X_value)
    y_raw = _np.asarray(y_value)

    if X.ndim != 2:
        raise ValueError("X must be a 2-D array with shape (n_samples, n_features)")
    if X.shape[0] == 0:
        raise ValueError("X must contain at least one training row")
    if X.shape[1] == 0:
        raise ValueError("X must contain at least one feature")
    if not _np.all(_np.isfinite(X)):
        raise ValueError("X must contain only finite values")

    if y_raw.ndim != 1:
        raise ValueError("y must be a 1-D array with shape (n_samples,)")
    if y_raw.shape[0] != X.shape[0]:
        raise ValueError("y length must match the number of rows in X")
    if _np.iscomplexobj(y_raw):
        raise ValueError("y must contain real integer class labels")
    if not _np.issubdtype(y_raw.dtype, _np.integer):
        raise TypeError("y must contain integer class labels")

    y = _np.asarray(y_raw, dtype=_np.int64)
    classes = _np.unique(y)
    if classes.size < 2:
        raise ValueError("y must contain at least two observed classes")
    if not _np.all((classes >= 0) & (classes <= 1)):
        raise ValueError("y must contain only binary labels 0 and 1")
    return X, y


def fit_gaussian_nb(X_value: ArrayLike, y_value: ArrayLike) -> GaussianNBParameters:
    """Fit population Gaussian parameters from the frozen W0-style dataset.

    Priors are empirical class frequencies. Means and variances use ddof=0.
    The teaching implementation does not apply variance smoothing.
    """

    X, y = _validate_training_data(X_value, y_value)
    classes = _np.unique(y)
    n_samples = X.shape[0]
    n_features = X.shape[1]

    class_prior = _np.empty(classes.size, dtype=_np.float64)
    means = _np.empty((classes.size, n_features), dtype=_np.float64)
    variances = _np.empty((classes.size, n_features), dtype=_np.float64)

    for class_index, class_label in enumerate(classes):
        rows = X[y == class_label]
        class_prior[class_index] = rows.shape[0] / n_samples
        means[class_index] = _np.mean(rows, axis=0, dtype=_np.float64)
        variances[class_index] = _np.var(
            rows,
            axis=0,
            ddof=0,
            dtype=_np.float64,
        )

    if not _np.all(_np.isfinite(class_prior)):
        raise ValueError("Computed class priors must be finite")
    if not _np.all(_np.isfinite(means)):
        raise ValueError("Computed class means must be finite")
    if not _np.all(_np.isfinite(variances)):
        raise ValueError("Computed class variances must be finite")
    if _np.any(variances <= 0.0):
        raise ValueError(
            "Gaussian feature variance must be positive; zero variance is outside this toy"
        )

    return GaussianNBParameters(
        classes=_np.asarray(classes, dtype=_np.int64),
        class_prior=_np.asarray(class_prior, dtype=_np.float64),
        means=_np.asarray(means, dtype=_np.float64),
        variances=_np.asarray(variances, dtype=_np.float64),
    )


def _validate_queries(
    model: GaussianNBParameters,
    X_query_value: ArrayLike,
) -> FloatArray:
    if not isinstance(model, GaussianNBParameters):
        raise TypeError("model must be a GaussianNBParameters instance")

    X_query = _as_float64_array("X_query", X_query_value)
    if X_query.ndim == 1:
        X_query = X_query.reshape(1, -1)
    if X_query.ndim != 2:
        raise ValueError("X_query must be a 1-D or 2-D array")
    if X_query.shape[0] == 0:
        raise ValueError("X_query must contain at least one query")
    if X_query.shape[1] != model.means.shape[1]:
        raise ValueError("X_query must have the same number of features as X")
    if not _np.all(_np.isfinite(X_query)):
        raise ValueError("X_query must contain only finite values")
    return X_query


def gaussian_log_joint(
    model: GaussianNBParameters,
    X_query_value: ArrayLike,
) -> FloatArray:
    """Return log(P(y=c)) + sum_j log(N(mu[c,j], var[c,j])) for each query."""

    X_query = _validate_queries(model, X_query_value)
    n_queries = X_query.shape[0]
    n_classes = model.classes.size
    log_joint = _np.empty((n_queries, n_classes), dtype=_np.float64)

    with _np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for class_index in range(n_classes):
            per_feature = (
                _np.log(2.0 * _np.pi * model.variances[class_index])
                + (X_query - model.means[class_index]) ** 2
                / model.variances[class_index]
            )
            normalizer = -0.5 * _np.sum(per_feature, axis=1)
            log_joint[:, class_index] = (
                _np.log(model.class_prior[class_index]) + normalizer
            )

    if not _np.all(_np.isfinite(log_joint)):
        raise ValueError("Computed Gaussian log joints must be finite")
    return log_joint


def gaussian_predict_proba(
    model: GaussianNBParameters,
    X_query_value: ArrayLike,
) -> FloatArray:
    """Normalize log joints into posterior class probabilities."""

    log_joint = gaussian_log_joint(model, X_query_value)
    shifted = log_joint - _np.max(log_joint, axis=1, keepdims=True)
    weights = _np.exp(shifted)
    posterior = weights / _np.sum(weights, axis=1, keepdims=True)

    if not _np.all(_np.isfinite(posterior)):
        raise ValueError("Computed posterior probabilities must be finite")
    return _np.asarray(posterior, dtype=_np.float64)


def gaussian_predict(
    model: GaussianNBParameters,
    X_query_value: ArrayLike,
) -> LabelArray:
    """Predict classes with ascending-class tie breaking.

    np.argmax returns the first, and model.classes is sorted ascending.
    """

    posterior = gaussian_predict_proba(model, X_query_value)
    positions = _np.argmax(posterior, axis=1)
    return _np.asarray(model.classes[positions], dtype=_np.int64)
