"""Deterministic verification for lesson 03.03.

Checks the frozen teaching calculations against the NumPy implementation.
The separate cross-check script supplies the independent pure-Python and
scikit-learn pathways.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from knn_implementation import (  # noqa: E402
    euclidean_distances,
    knn_predict,
    manhattan_distances,
)

RTOL = 0.0
ATOL = 1e-12
HAND_ATOL = 5e-7

X_TRAIN = np.array(
    [
        [1.5, 1.5],
        [3.0, 1.0],
        [4.0, 0.5],
        [3.0, 4.0],
        [3.0, 5.5],
        [5.0, 5.0],
    ],
    dtype=np.float64,
)
Y_TRAIN = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
X_QUERY = np.array(
    [[3.0, 3.0], [3.0, 1.5], [4.5, 4.5]],
    dtype=np.float64,
)
Y_TRUE_QUERY = np.array([0.0, 0.0, 1.0], dtype=np.float64)

EXPECTED_EUCLIDEAN = np.array(
    [
        [
            math.sqrt(4.5),
            2.0,
            math.sqrt(7.25),
            1.0,
            2.5,
            math.sqrt(8.0),
        ],
        [
            1.5,
            0.5,
            math.sqrt(2.0),
            2.5,
            4.0,
            math.sqrt(16.25),
        ],
        [
            math.sqrt(18.0),
            math.sqrt(14.5),
            math.sqrt(16.25),
            math.sqrt(2.5),
            math.sqrt(3.25),
            math.sqrt(0.5),
        ],
    ],
    dtype=np.float64,
)
EXPECTED_MANHATTAN = np.array(
    [
        [3.0, 2.0, 3.5, 1.0, 2.5, 4.0],
        [1.5, 0.5, 2.0, 2.5, 4.0, 5.5],
        [6.0, 5.0, 4.5, 2.0, 2.5, 1.0],
    ],
    dtype=np.float64,
)
EXPECTED_RANKS = {
    "euclidean": [
        [3, 1, 0, 4, 2, 5],
        [1, 2, 0, 3, 4, 5],
        [5, 3, 4, 1, 2, 0],
    ],
    "manhattan": [
        [3, 1, 4, 0, 2, 5],
        [1, 0, 2, 3, 4, 5],
        [5, 3, 4, 2, 1, 0],
    ],
}
EXPECTED_PREDICTIONS = {
    "euclidean": {
        1: [1.0, 0.0, 1.0],
        3: [0.0, 0.0, 1.0],
        5: [0.0, 0.0, 1.0],
        6: [1.0, 0.0, 1.0],
    },
    "manhattan": {
        1: [1.0, 0.0, 1.0],
        3: [1.0, 0.0, 1.0],
        5: [0.0, 0.0, 1.0],
        6: [1.0, 0.0, 1.0],
    },
}


def assert_raises(
    error_type: type[Exception],
    expected_fragment: str,
    function: Callable[[], object],
) -> None:
    """Assert a validation error type and its useful message fragment."""
    try:
        function()
    except error_type as exc:
        assert expected_fragment in str(exc), (
            f"Expected {expected_fragment!r} in {str(exc)!r}"
        )
    else:
        raise AssertionError(
            f"Expected {error_type.__name__} containing {expected_fragment!r}"
        )


def test_frozen_arrays_and_distances() -> tuple[np.ndarray, np.ndarray]:
    """Check frozen input structure and both complete distance matrices."""
    assert X_TRAIN.shape == (6, 2)
    assert Y_TRAIN.shape == (6,)
    assert X_QUERY.shape == (3, 2)
    assert Y_TRUE_QUERY.shape == (3,)
    assert X_TRAIN.dtype == Y_TRAIN.dtype == X_QUERY.dtype == np.float64
    assert np.all(np.isfinite(X_TRAIN))
    assert np.all(np.isfinite(X_QUERY))
    np.testing.assert_array_equal(np.unique(Y_TRAIN), np.array([0.0, 1.0]))

    euclidean = euclidean_distances(X_QUERY, X_TRAIN)
    manhattan = manhattan_distances(X_QUERY, X_TRAIN)
    assert euclidean.shape == manhattan.shape == (3, 6)
    assert euclidean.dtype == manhattan.dtype == np.float64
    np.testing.assert_allclose(
        euclidean, EXPECTED_EUCLIDEAN, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        manhattan, EXPECTED_MANHATTAN, rtol=RTOL, atol=ATOL
    )

    rounded_euclidean = np.array(
        [
            [2.121320, 2.000000, 2.692582, 1.000000, 2.500000, 2.828427],
            [1.500000, 0.500000, 1.414214, 2.500000, 4.000000, 4.031129],
            [4.242641, 3.807887, 4.031129, 1.581139, 1.802776, 0.707107],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        euclidean, rounded_euclidean, rtol=RTOL, atol=HAND_ATOL
    )
    return euclidean, manhattan


def test_rankings_and_all_predictions(
    euclidean: np.ndarray,
    manhattan: np.ndarray,
) -> None:
    """Check every frozen order and all 24 query/K/metric predictions."""
    matrices = {"euclidean": euclidean, "manhattan": manhattan}
    for metric, distances in matrices.items():
        for query_index, distance_row in enumerate(distances):
            ranking = np.argsort(distance_row, kind="stable")
            np.testing.assert_array_equal(
                ranking, np.array(EXPECTED_RANKS[metric][query_index])
            )
        for k, expected in EXPECTED_PREDICTIONS[metric].items():
            predicted = knn_predict(distances, Y_TRAIN, k)
            np.testing.assert_array_equal(
                predicted, np.array(expected, dtype=np.float64)
            )
            assert predicted.dtype == np.float64

    for distances in matrices.values():
        nearest = np.argsort(distances, axis=1, kind="stable")[:, 0]
        np.testing.assert_array_equal(
            knn_predict(distances, Y_TRAIN, 1), Y_TRAIN[nearest]
        )


def test_metric_properties_and_rounding_gap() -> None:
    """Check metric properties, distinct-point positivity, and ranking margin."""
    pairwise = {
        "euclidean": euclidean_distances(X_TRAIN, X_TRAIN),
        "manhattan": manhattan_distances(X_TRAIN, X_TRAIN),
    }
    triples = ((0, 3, 5), (1, 4, 5), (0, 1, 2), (2, 4, 5))

    for matrix in pairwise.values():
        assert np.all(matrix >= 0.0)
        np.testing.assert_array_equal(np.diag(matrix), np.zeros(6))
        np.testing.assert_allclose(matrix, matrix.T, rtol=RTOL, atol=ATOL)
        assert np.all(matrix[~np.eye(6, dtype=bool)] > 0.0)
        for start, middle, end in triples:
            assert (
                matrix[start, end]
                <= matrix[start, middle] + matrix[middle, end] + ATOL
            )

    manhattan = pairwise["manhattan"]
    assert manhattan[0, 5] == manhattan[0, 3] + manhattan[3, 5] == 7.0
    assert manhattan[0, 2] == manhattan[0, 1] + manhattan[1, 2] == 3.5

    query_matrices = (
        euclidean_distances(X_QUERY, X_TRAIN),
        manhattan_distances(X_QUERY, X_TRAIN),
    )
    gaps = []
    for matrix in query_matrices:
        assert all(np.unique(row).size == X_TRAIN.shape[0] for row in matrix)
        gaps.extend(np.diff(np.sort(matrix, axis=1), axis=1).ravel().tolist())
    minimum_gap = min(gaps)
    np.testing.assert_allclose(
        minimum_gap, math.sqrt(16.25) - 4.0, rtol=RTOL, atol=ATOL
    )
    assert minimum_gap > 1e-3


def test_vote_ties_and_k_equals_n_majority() -> None:
    """Check both natural vote ties and the auxiliary global-majority case."""
    euclidean = euclidean_distances(X_QUERY, X_TRAIN)
    manhattan = manhattan_distances(X_QUERY, X_TRAIN)
    np.testing.assert_array_equal(
        knn_predict(euclidean, Y_TRAIN, 6), [1.0, 0.0, 1.0]
    )
    np.testing.assert_array_equal(
        knn_predict(manhattan, Y_TRAIN, 6), [1.0, 0.0, 1.0]
    )

    y_auxiliary = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    auxiliary_distances = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    np.testing.assert_array_equal(
        knn_predict(auxiliary_distances, y_auxiliary, 6), [0.0]
    )

    distance_tie = np.array([[1.0, 1.0]], dtype=np.float64)
    np.testing.assert_array_equal(
        knn_predict(distance_tie, np.array([0.0, 1.0]), 1), [0.0]
    )


def test_accuracy_is_only_synthetic_bookkeeping() -> None:
    """Reproduce the fixed counts without interpreting them as performance."""
    euclidean = euclidean_distances(X_QUERY, X_TRAIN)
    manhattan = manhattan_distances(X_QUERY, X_TRAIN)
    expected_matches = {
        "euclidean": {1: 2, 3: 3, 5: 3, 6: 2},
        "manhattan": {1: 2, 3: 2, 5: 3, 6: 2},
    }
    for metric, distances in (
        ("euclidean", euclidean),
        ("manhattan", manhattan),
    ):
        for k, expected_count in expected_matches[metric].items():
            predictions = knn_predict(distances, Y_TRAIN, k)
            assert np.count_nonzero(predictions == Y_TRUE_QUERY) == expected_count

    assert EXPECTED_PREDICTIONS["euclidean"][5][0] == 0.0
    assert EXPECTED_PREDICTIONS["euclidean"][6][0] == 1.0
    assert EXPECTED_PREDICTIONS["manhattan"][5][0] == 0.0
    assert EXPECTED_PREDICTIONS["manhattan"][6][0] == 1.0


def test_input_validation() -> None:
    """Exercise the frozen input and K validation contract."""
    assert_raises(TypeError, "integer", lambda: knn_predict([[0, 1]], [0, 1], 2.5))
    assert_raises(TypeError, "integer", lambda: knn_predict([[0, 1]], [0, 1], True))
    assert_raises(ValueError, "positive integer", lambda: knn_predict([[0, 1]], [0, 1], 0))
    assert_raises(ValueError, "cannot exceed", lambda: knn_predict([[0, 1]], [0, 1], 3))

    assert_raises(ValueError, "2-D", lambda: euclidean_distances([1, 2], X_TRAIN))
    assert_raises(ValueError, "2-D", lambda: manhattan_distances(X_QUERY, [1, 2]))
    assert_raises(
        ValueError,
        "at least one example",
        lambda: euclidean_distances(np.empty((0, 2)), X_TRAIN),
    )
    assert_raises(
        ValueError,
        "at least one example",
        lambda: manhattan_distances(X_QUERY, np.empty((0, 2))),
    )
    assert_raises(
        ValueError,
        "at least one feature",
        lambda: euclidean_distances(np.empty((1, 0)), np.empty((1, 0))),
    )
    assert_raises(
        ValueError,
        "same number of features",
        lambda: manhattan_distances([[1.0, 2.0]], [[1.0, 2.0, 3.0]]),
    )
    assert_raises(
        ValueError,
        "finite values",
        lambda: euclidean_distances([[np.nan, 0.0]], X_TRAIN),
    )
    assert_raises(
        ValueError,
        "finite values",
        lambda: manhattan_distances(X_QUERY, [[np.inf, 0.0]]),
    )
    assert_raises(
        ValueError,
        "must be finite",
        lambda: euclidean_distances([[1e308, 1e308]], [[-1e308, -1e308]]),
    )

    assert_raises(ValueError, "2-D", lambda: knn_predict([0, 1], [0, 1], 1))
    assert_raises(
        ValueError,
        "1-D",
        lambda: knn_predict([[0, 1]], [[0, 1]], 1),
    )
    assert_raises(
        ValueError,
        "at least one query",
        lambda: knn_predict(np.empty((0, 2)), [0, 1], 1),
    )
    assert_raises(
        ValueError,
        "at least one label",
        lambda: knn_predict([[0, 1]], [], 1),
    )
    assert_raises(
        ValueError,
        "length must match",
        lambda: knn_predict([[0, 1]], [0], 1),
    )
    assert_raises(
        ValueError,
        "finite values",
        lambda: knn_predict([[0, np.inf]], [0, 1], 1),
    )
    assert_raises(
        ValueError,
        "finite values",
        lambda: knn_predict([[0, 1]], [0, np.nan], 1),
    )
    assert_raises(
        ValueError,
        "non-negative",
        lambda: knn_predict([[0, -1]], [0, 1], 1),
    )
    assert_raises(
        ValueError,
        "binary labels",
        lambda: knn_predict([[0, 1]], [0, 2], 1),
    )
    assert_raises(
        ValueError,
        "real values",
        lambda: knn_predict([[0 + 1j, 1]], [0, 1], 1),
    )


def main() -> None:
    euclidean, manhattan = test_frozen_arrays_and_distances()
    test_rankings_and_all_predictions(euclidean, manhattan)
    test_metric_properties_and_rounding_gap()
    test_vote_ties_and_k_equals_n_majority()
    test_accuracy_is_only_synthetic_bookkeeping()
    test_input_validation()
    print("PASS: 03.03 frozen KNN arithmetic and deterministic checks.")


if __name__ == "__main__":
    main()
