"""Private W4 independent and scikit-learn checks for lesson 03.03."""

from __future__ import annotations

import math

import numpy as np
import sklearn
from sklearn.neighbors import KNeighborsClassifier

RTOL = 0.0
ATOL = 1e-12
EXPECTED_SKLEARN_VERSION = "1.5.1"

X_TRAIN_PY = [
    (1.5, 1.5),
    (3.0, 1.0),
    (4.0, 0.5),
    (3.0, 4.0),
    (3.0, 5.5),
    (5.0, 5.0),
]
Y_TRAIN_PY = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
X_QUERY_PY = [(3.0, 3.0), (3.0, 1.5), (4.5, 4.5)]
Y_TRUE_PY = [0.0, 0.0, 1.0]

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


def pure_distance(
    left: tuple[float, ...],
    right: tuple[float, ...],
    metric: str,
) -> float:
    """Compute one distance with Python scalars and no lesson implementation."""
    differences = [left[j] - right[j] for j in range(len(left))]
    if metric == "euclidean":
        return math.sqrt(sum(value * value for value in differences))
    if metric == "manhattan":
        return sum(abs(value) for value in differences)
    raise ValueError(f"Unknown metric: {metric}")


def pure_prediction(
    distances: list[float],
    labels: list[float],
    k: int,
) -> tuple[float, list[int]]:
    """Rank and vote using Python sorting and counting only."""
    order = sorted(range(len(distances)), key=lambda index: (distances[index], index))
    selected = order[:k]
    votes = [labels[index] for index in selected]
    count_0 = votes.count(0.0)
    count_1 = votes.count(1.0)
    if count_0 == count_1:
        return votes[0], selected
    return (0.0 if count_0 > count_1 else 1.0), selected


def test_pure_python_pathway() -> dict[str, list[list[float]]]:
    """Reproduce distances, rankings, all predictions, and accuracy in Python."""
    distance_tables: dict[str, list[list[float]]] = {}
    for metric in ("euclidean", "manhattan"):
        metric_rows = []
        for query_index, query in enumerate(X_QUERY_PY):
            distances = [
                pure_distance(query, training_point, metric)
                for training_point in X_TRAIN_PY
            ]
            ranking = sorted(
                range(len(distances)),
                key=lambda index: (distances[index], index),
            )
            assert ranking == EXPECTED_RANKS[metric][query_index]
            metric_rows.append(distances)

            for k, expected in EXPECTED_PREDICTIONS[metric].items():
                prediction, selected = pure_prediction(
                    distances, Y_TRAIN_PY, k
                )
                assert selected == ranking[:k]
                assert prediction == expected[query_index]

            assert all(math.isfinite(value) and value >= 0.0 for value in distances)
        distance_tables[metric] = metric_rows

    for metric in ("euclidean", "manhattan"):
        for left_index, left in enumerate(X_TRAIN_PY):
            assert pure_distance(left, left, metric) == 0.0
            for right_index, right in enumerate(X_TRAIN_PY):
                left_right = pure_distance(left, right, metric)
                right_left = pure_distance(right, left, metric)
                assert math.isclose(left_right, right_left, rel_tol=0.0, abs_tol=ATOL)
                if left_index != right_index:
                    assert left_right > 0.0

        for start, middle, end in (
            (0, 3, 5),
            (1, 4, 5),
            (0, 1, 2),
            (2, 4, 5),
        ):
            direct = pure_distance(
                X_TRAIN_PY[start], X_TRAIN_PY[end], metric
            )
            via_middle = pure_distance(
                X_TRAIN_PY[start], X_TRAIN_PY[middle], metric
            ) + pure_distance(X_TRAIN_PY[middle], X_TRAIN_PY[end], metric)
            assert direct <= via_middle + ATOL

    manhattan_0_5 = pure_distance(
        X_TRAIN_PY[0], X_TRAIN_PY[5], "manhattan"
    )
    manhattan_0_3_3_5 = pure_distance(
        X_TRAIN_PY[0], X_TRAIN_PY[3], "manhattan"
    ) + pure_distance(X_TRAIN_PY[3], X_TRAIN_PY[5], "manhattan")
    assert manhattan_0_5 == manhattan_0_3_3_5 == 7.0

    manhattan_0_2 = pure_distance(
        X_TRAIN_PY[0], X_TRAIN_PY[2], "manhattan"
    )
    manhattan_0_1_1_2 = pure_distance(
        X_TRAIN_PY[0], X_TRAIN_PY[1], "manhattan"
    ) + pure_distance(X_TRAIN_PY[1], X_TRAIN_PY[2], "manhattan")
    assert manhattan_0_2 == manhattan_0_1_1_2 == 3.5

    accuracy_counts = {}
    for metric in ("euclidean", "manhattan"):
        for k in (1, 3, 5, 6):
            predictions = [
                pure_prediction(
                    [
                        pure_distance(query, point, metric)
                        for point in X_TRAIN_PY
                    ],
                    Y_TRAIN_PY,
                    k,
                )[0]
                for query in X_QUERY_PY
            ]
            accuracy_counts[(metric, k)] = sum(
                prediction == truth
                for prediction, truth in zip(predictions, Y_TRUE_PY, strict=True)
            )
    assert accuracy_counts == {
        ("euclidean", 1): 2,
        ("euclidean", 3): 3,
        ("euclidean", 5): 3,
        ("euclidean", 6): 2,
        ("manhattan", 1): 2,
        ("manhattan", 3): 2,
        ("manhattan", 5): 3,
        ("manhattan", 6): 2,
    }

    return distance_tables


def test_sklearn_pathway(
    pure_distance_tables: dict[str, list[list[float]]],
) -> None:
    """Compare the frozen cases with the repository-pinned sklearn version."""
    if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
        raise RuntimeError(
            "This cross-check requires scikit-learn "
            f"{EXPECTED_SKLEARN_VERSION}; found {sklearn.__version__}"
        )

    defaults = KNeighborsClassifier().get_params()
    assert defaults["n_neighbors"] == 5
    assert defaults["weights"] == "uniform"
    assert defaults["algorithm"] == "auto"
    assert defaults["metric"] == "minkowski"
    assert defaults["p"] == 2

    X_train = np.asarray(X_TRAIN_PY, dtype=np.float64)
    y_train = np.asarray(Y_TRAIN_PY, dtype=np.float64)
    X_query = np.asarray(X_QUERY_PY, dtype=np.float64)

    for metric in ("euclidean", "manhattan"):
        expected_distances = np.asarray(
            pure_distance_tables[metric], dtype=np.float64
        )
        expected_rank = np.asarray(EXPECTED_RANKS[metric], dtype=np.intp)

        for k in (1, 3, 5):
            estimator = KNeighborsClassifier(
                n_neighbors=k,
                metric=metric,
                algorithm="brute",
                weights="uniform",
            )
            estimator.fit(X_train, y_train)
            predictions = estimator.predict(X_query)
            np.testing.assert_array_equal(
                predictions,
                np.asarray(EXPECTED_PREDICTIONS[metric][k], dtype=np.float64),
            )
            assert predictions.dtype == np.float64
            np.testing.assert_array_equal(
                estimator.classes_, np.array([0.0, 1.0], dtype=np.float64)
            )

        estimator_all = KNeighborsClassifier(
            n_neighbors=6,
            metric=metric,
            algorithm="brute",
            weights="uniform",
        )
        estimator_all.fit(X_train, y_train)
        observed_tied_predictions = estimator_all.predict(X_query)
        np.testing.assert_array_equal(observed_tied_predictions, [0.0, 0.0, 0.0])

        sklearn_distances, sklearn_indices = estimator_all.kneighbors(
            X_query,
            n_neighbors=X_train.shape[0],
            return_distance=True,
        )
        np.testing.assert_array_equal(sklearn_indices, expected_rank)
        np.testing.assert_allclose(
            sklearn_distances,
            np.take_along_axis(expected_distances, expected_rank, axis=1),
            rtol=RTOL,
            atol=ATOL,
        )


def main() -> None:
    pure_distance_tables = test_pure_python_pathway()
    test_sklearn_pathway(pure_distance_tables)
    print("PASS: independent Python and scikit-learn 1.5.1 cross-checks.")
    print(
        "      K=1,3,5 predictions agree; K=6 observed sklearn tie result "
        "[0, 0, 0] differs from lesson convention [1, 0, 1]."
    )


if __name__ == "__main__":
    main()
