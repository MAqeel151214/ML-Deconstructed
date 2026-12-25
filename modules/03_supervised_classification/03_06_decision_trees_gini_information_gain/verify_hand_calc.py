"""Deterministic W3 verification for 03.06 Gini/information-gain trees."""

from __future__ import annotations

import math

import numpy as np

from w3_implementation import (
    build_tree,
    entropy_impurity,
    find_best_split,
    gini_impurity,
    leaf_count,
    predict,
    tree_depth,
    weighted_impurity,
)


RTOL = 1e-12
ATOL = 1e-12

X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]])
Y = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.int64)
PROBES = np.array([[2.5], [3.5], [4.5], [8.0]])

ROOT_THRESHOLDS = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
ROOT_GINI = np.array(
    [
        0.42857142857142855,
        0.33333333333333337,
        0.4666666666666667,
        0.375,
        0.4666666666666667,
        0.5,
        0.42857142857142855,
    ]
)
ROOT_GINI_GAIN = np.array(
    [
        0.07142857142857145,
        0.16666666666666663,
        0.03333333333333333,
        0.125,
        0.03333333333333333,
        0.0,
        0.07142857142857151,
    ]
)
ROOT_ENTROPY = np.array(
    [
        0.8620746190299701,
        0.6887218755408672,
        0.9512050593046015,
        0.8112781244591328,
        0.9512050593046015,
        1.0,
        0.8620746190299701,
    ]
)
ROOT_INFO_GAIN = np.array(
    [
        0.13792538097002993,
        0.31127812445913283,
        0.04879494069539847,
        0.18872187554086717,
        0.04879494069539847,
        0.0,
        0.13792538097002993,
    ]
)

RIGHT_THRESHOLDS = np.array([3.5, 4.5, 5.5, 6.5, 7.5])
RIGHT_GINI = np.array(
    [0.4, 0.41666666666666663, 0.4444444444444445, 0.41666666666666663, 0.4]
)
RIGHT_GINI_GAIN = np.array(
    [
        0.04444444444444445,
        0.027777777777777846,
        0.0,
        0.027777777777777846,
        0.04444444444444445,
    ]
)
RIGHT_ENTROPY = np.array(
    [
        0.8091254953788906,
        0.8741854163060885,
        0.9182958340544896,
        0.8741854163060885,
        0.8091254953788906,
    ]
)
RIGHT_INFO_GAIN = np.array(
    [
        0.109170338675599,
        0.044110417748401076,
        0.0,
        0.044110417748401076,
        0.109170338675599,
    ]
)


def pure_impurity(labels, criterion):
    counts = [sum(1 for label in labels if label == c) for c in (0, 1)]
    probabilities = [count / len(labels) for count in counts if count]
    if criterion == "gini":
        return 1.0 - sum(probability**2 for probability in probabilities)
    return -sum(probability * math.log2(probability) for probability in probabilities)


def pure_table(x_values, labels, criterion):
    unique = sorted(set(x_values))
    thresholds = [
        (left + right) / 2.0
        for left, right in zip(unique[:-1], unique[1:], strict=True)
    ]
    rows = []
    parent = pure_impurity(labels, criterion)
    for threshold in thresholds:
        left = [label for value, label in zip(x_values, labels, strict=True) if value <= threshold]
        right = [label for value, label in zip(x_values, labels, strict=True) if value > threshold]
        child = (len(left) / len(labels)) * pure_impurity(left, criterion)
        child += (len(right) / len(labels)) * pure_impurity(right, criterion)
        rows.append((threshold, child, parent - child))
    return rows


def assert_raises(exception_type, function):
    try:
        function()
    except exception_type:
        return
    raise AssertionError(f"Expected {exception_type.__name__}")


def main() -> None:
    x_values = X[:, 0].tolist()
    labels = Y.tolist()

    np.testing.assert_allclose(gini_impurity(Y), 0.5, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(entropy_impurity(Y), 1.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(gini_impurity([0, 0]), 0.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(entropy_impurity([1, 1]), 0.0, rtol=RTOL, atol=ATOL)

    root_gini_rows = pure_table(x_values, labels, "gini")
    root_entropy_rows = pure_table(x_values, labels, "entropy")
    np.testing.assert_allclose(
        [row[0] for row in root_gini_rows],
        ROOT_THRESHOLDS,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[1] for row in root_gini_rows],
        ROOT_GINI,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[2] for row in root_gini_rows],
        ROOT_GINI_GAIN,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[1] for row in root_entropy_rows],
        ROOT_ENTROPY,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[2] for row in root_entropy_rows],
        ROOT_INFO_GAIN,
        rtol=RTOL,
        atol=ATOL,
    )

    root_gini = find_best_split(X, Y, "gini")
    root_entropy = find_best_split(X, Y, "entropy")
    assert root_gini is not None and root_entropy is not None
    np.testing.assert_allclose(root_gini.threshold, 2.5, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(root_gini.gain, 1.0 / 6.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        root_entropy.threshold,
        2.5,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        root_entropy.gain,
        0.31127812445913283,
        rtol=RTOL,
        atol=ATOL,
    )
    assert (root_gini.left_count, root_gini.right_count) == (2, 6)

    right_mask = X[:, 0] > 2.5
    right_x = X[right_mask]
    right_y = Y[right_mask]
    right_gini_rows = pure_table(right_x[:, 0].tolist(), right_y.tolist(), "gini")
    right_entropy_rows = pure_table(
        right_x[:, 0].tolist(),
        right_y.tolist(),
        "entropy",
    )
    np.testing.assert_allclose(
        [row[0] for row in right_gini_rows],
        RIGHT_THRESHOLDS,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[1] for row in right_gini_rows],
        RIGHT_GINI,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[2] for row in right_gini_rows],
        RIGHT_GINI_GAIN,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[1] for row in right_entropy_rows],
        RIGHT_ENTROPY,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[2] for row in right_entropy_rows],
        RIGHT_INFO_GAIN,
        rtol=RTOL,
        atol=ATOL,
    )

    right_split = find_best_split(right_x, right_y, "gini")
    assert right_split is not None
    np.testing.assert_allclose(right_split.threshold, 3.5, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        right_split.gain,
        0.04444444444444445,
        rtol=RTOL,
        atol=ATOL,
    )

    tree = build_tree(X, Y, criterion="gini", max_depth=2)
    assert tree.threshold == 2.5
    assert tree.left is not None and tree.right is not None
    assert tree.left.threshold is None
    assert tree.left.prediction == 0
    assert tree.left.n_samples == 2
    assert tree.right.threshold == 3.5
    assert tree.right.left is not None and tree.right.right is not None
    assert tree.right.left.prediction == 1
    assert tree.right.right.prediction == 1
    assert tree.right.right.n_samples == 5
    np.testing.assert_allclose(
        tree.right.impurity,
        4.0 / 9.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        tree.right.right.impurity,
        12.0 / 25.0,
        rtol=RTOL,
        atol=ATOL,
    )
    assert tree_depth(tree) == 2
    assert leaf_count(tree) == 3

    expected_training = np.array([0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    training_predictions = predict(tree, X)
    np.testing.assert_array_equal(training_predictions, expected_training)
    np.testing.assert_allclose(
        np.mean(training_predictions == Y),
        0.75,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(
        predict(tree, PROBES),
        np.array([0, 1, 1, 1], dtype=np.int64),
    )

    entropy_tree = build_tree(X, Y, criterion="entropy", max_depth=2)
    assert entropy_tree.threshold == 2.5
    assert entropy_tree.right is not None
    assert entropy_tree.right.threshold == 3.5
    np.testing.assert_array_equal(predict(entropy_tree, X), expected_training)
    np.testing.assert_array_equal(
        predict(entropy_tree, PROBES),
        np.array([0, 1, 1, 1], dtype=np.int64),
    )

    # Weighted impurity directly checks the root winner's 2/8 and 6/8 weights.
    np.testing.assert_allclose(
        weighted_impurity([0, 0], [1, 0, 1, 1, 0, 1], "gini"),
        1.0 / 3.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        weighted_impurity([0, 0], [1, 0, 1, 1, 0, 1], "entropy"),
        0.6887218755408672,
        rtol=RTOL,
        atol=ATOL,
    )

    # Available-runtime scikit-learn cross-check.
    try:
        from sklearn.tree import DecisionTreeClassifier

        for criterion in ("gini", "entropy"):
            sklearn_tree = DecisionTreeClassifier(
                criterion=criterion,
                max_depth=2,
                min_samples_leaf=1,
                random_state=0,
            ).fit(X, Y)
            np.testing.assert_array_equal(
                sklearn_tree.predict(X),
                expected_training,
            )
            np.testing.assert_array_equal(
                sklearn_tree.predict(PROBES),
                np.array([0, 1, 1, 1], dtype=np.int64),
            )
            assert sklearn_tree.get_depth() == 2
            assert sklearn_tree.get_n_leaves() == 3
            non_leaves = sklearn_tree.tree_.threshold[
                sklearn_tree.tree_.threshold >= 0.0
            ]
            np.testing.assert_allclose(
                non_leaves,
                np.array([2.5, 3.5]),
                rtol=RTOL,
                atol=ATOL,
            )
        sklearn_status = "available"
    except ImportError:
        sklearn_status = "not installed"

    assert_raises(ValueError, lambda: gini_impurity([]))
    assert_raises(TypeError, lambda: gini_impurity([0.0, 1.0]))
    assert_raises(ValueError, lambda: gini_impurity([0, 2]))
    assert_raises(ValueError, lambda: entropy_impurity(np.array([[0, 1]])))
    assert_raises(ValueError, lambda: find_best_split(np.empty((0, 1)), []))
    assert_raises(ValueError, lambda: find_best_split(np.ones((8, 2)), Y))
    assert_raises(ValueError, lambda: find_best_split(X, Y[:-1]))
    assert_raises(ValueError, lambda: find_best_split(X, Y, "misclassification"))
    assert_raises(ValueError, lambda: build_tree(X, Y, max_depth=-1))
    assert_raises(TypeError, lambda: build_tree(X, Y, max_depth=2.0))
    constant_tree = build_tree(np.ones((8, 1)), Y, max_depth=2)
    assert constant_tree.threshold is None
    assert constant_tree.prediction == 0
    assert_raises(ValueError, lambda: predict(tree, np.array([[np.nan]])))
    assert_raises(ValueError, lambda: predict(tree, np.empty((0, 1))))
    assert_raises(TypeError, lambda: predict(object(), X))

    print("PASS: frozen root/right-child gains, thresholds, tree, and probes.")
    print("available NumPy:", np.__version__)
    print("scikit-learn runtime:", sklearn_status)


if __name__ == "__main__":
    main()
