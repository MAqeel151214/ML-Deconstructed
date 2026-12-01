"""Teaching implementation for 03.03 — KNN: Distance Metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def _as_float64_array(name: str, values: ArrayLike) -> FloatArray:
    """Convert real array-like input to float64 without discarding imaginary parts."""
    raw_values = np.asarray(values)
    if np.iscomplexobj(raw_values):
        raise ValueError(f"{name} must contain real values")
    return np.asarray(raw_values, dtype=np.float64)


def _validated_feature_matrices(
    X_query_value: ArrayLike,
    X_train_value: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Convert and validate query and training feature matrices."""
    X_query = _as_float64_array("X_query", X_query_value)
    X_train = _as_float64_array("X_train", X_train_value)

    if X_query.ndim != 2:
        raise ValueError("X_query must be a 2-D array with shape (n_query, n_features)")
    if X_train.ndim != 2:
        raise ValueError("X_train must be a 2-D array with shape (n_train, n_features)")
    if X_query.shape[0] == 0 or X_train.shape[0] == 0:
        raise ValueError("X_query and X_train must contain at least one example")
    if X_query.shape[1] == 0 or X_train.shape[1] == 0:
        raise ValueError("X_query and X_train must contain at least one feature")
    if X_query.shape[1] != X_train.shape[1]:
        raise ValueError("X_query and X_train must have the same number of features")
    if not (np.all(np.isfinite(X_query)) and np.all(np.isfinite(X_train))):
        raise ValueError("X_query and X_train must contain only finite values")

    return X_query, X_train


def euclidean_distances(
    X_query: ArrayLike,
    X_train: ArrayLike,
) -> FloatArray:
    """Return pairwise Euclidean distances with shape (n_query, n_train).

    The implementation keeps the arithmetic visible:
    component differences -> squared differences -> sum -> square root.
    """
    X_query_arr, X_train_arr = _validated_feature_matrices(X_query, X_train)

    with np.errstate(over="ignore", invalid="ignore"):
        differences = X_query_arr[:, np.newaxis, :] - X_train_arr[np.newaxis, :, :]
        squared_differences = differences**2
        squared_sums = np.sum(squared_differences, axis=2, dtype=np.float64)
        distances = np.sqrt(squared_sums)

    if not np.all(np.isfinite(distances)):
        raise ValueError("Computed Euclidean distances must be finite")

    return np.asarray(distances, dtype=np.float64)


def manhattan_distances(
    X_query: ArrayLike,
    X_train: ArrayLike,
) -> FloatArray:
    """Return pairwise Manhattan distances with shape (n_query, n_train).

    The implementation keeps the arithmetic visible:
    component differences -> absolute differences -> sum.
    """
    X_query_arr, X_train_arr = _validated_feature_matrices(X_query, X_train)

    with np.errstate(over="ignore", invalid="ignore"):
        differences = X_query_arr[:, np.newaxis, :] - X_train_arr[np.newaxis, :, :]
        absolute_differences = np.abs(differences)
        distances = np.sum(absolute_differences, axis=2, dtype=np.float64)

    if not np.all(np.isfinite(distances)):
        raise ValueError("Computed Manhattan distances must be finite")

    return np.asarray(distances, dtype=np.float64)


def knn_predict(
    distances: ArrayLike,
    y_train: ArrayLike,
    k: int,
) -> FloatArray:
    """Predict binary labels from a query-by-training distance matrix.

    Each row of ``distances`` belongs to one query and each column to one
    training example. Distance ties retain ascending training index via a
    stable sort. If the class vote is tied, the nearest selected example's
    class is used, following this lesson's explicit convention.
    """
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer")
    if k < 1:
        raise ValueError("k must be a positive integer")

    distances_arr = _as_float64_array("distances", distances)
    y_train_arr = _as_float64_array("y_train", y_train)

    if distances_arr.ndim != 2:
        raise ValueError("distances must be a 2-D array with shape (n_query, n_train)")
    if y_train_arr.ndim != 1:
        raise ValueError("y_train must be a 1-D array with shape (n_train,)")
    if distances_arr.shape[0] == 0 or distances_arr.shape[1] == 0:
        raise ValueError(
            "distances must contain at least one query and one training example"
        )
    if y_train_arr.shape[0] == 0:
        raise ValueError("y_train must contain at least one label")
    if y_train_arr.shape[0] != distances_arr.shape[1]:
        raise ValueError("y_train length must match the number of distance columns")
    if not (np.all(np.isfinite(distances_arr)) and np.all(np.isfinite(y_train_arr))):
        raise ValueError("distances and y_train must contain only finite values")
    if np.any(distances_arr < 0.0):
        raise ValueError("distances must be non-negative")
    if not np.all((y_train_arr == 0.0) | (y_train_arr == 1.0)):
        raise ValueError("y_train must contain only binary labels 0 and 1")
    if k > distances_arr.shape[1]:
        raise ValueError("k cannot exceed the number of training examples")

    predictions = np.empty(distances_arr.shape[0], dtype=np.float64)
    for query_index, distance_row in enumerate(distances_arr):
        neighbor_indices = np.argsort(distance_row, kind="stable")[:k]
        neighbor_labels = y_train_arr[neighbor_indices]
        class_0_count = np.count_nonzero(neighbor_labels == 0.0)
        class_1_count = np.count_nonzero(neighbor_labels == 1.0)

        if class_0_count == class_1_count:
            predictions[query_index] = neighbor_labels[0]
        elif class_0_count > class_1_count:
            predictions[query_index] = 0.0
        else:
            predictions[query_index] = 1.0

    return predictions
