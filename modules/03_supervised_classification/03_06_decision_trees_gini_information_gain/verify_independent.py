"""Independent W4 verification for 03.06 Gini/information-gain trees.

The pure-Python pathway does not import the W3 implementation.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.tree import DecisionTreeClassifier


X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
Y = [0, 0, 1, 0, 1, 1, 0, 1]
PROBES = [2.5, 3.5, 4.5, 8.0]
RTOL = 1e-12
ATOL = 1e-12

ROOT_GINI_GAIN = [0.07142857142857145, 0.16666666666666663, 0.03333333333333333, 0.125, 0.03333333333333333, 0.0, 0.07142857142857151]
ROOT_INFO_GAIN = [0.13792538097002993, 0.31127812445913283, 0.04879494069539847, 0.18872187554086717, 0.04879494069539847, 0.0, 0.13792538097002993]
RIGHT_GINI_GAIN = [0.04444444444444445, 0.027777777777777846, 0.0, 0.027777777777777846, 0.04444444444444445]
RIGHT_INFO_GAIN = [0.109170338675599, 0.044110417748401076, 0.0, 0.044110417748401076, 0.109170338675599]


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
    parent = pure_impurity(labels, criterion)
    table = []
    for threshold in thresholds:
        left = [
            label
            for value, label in zip(x_values, labels, strict=True)
            if value <= threshold
        ]
        right = [
            label
            for value, label in zip(x_values, labels, strict=True)
            if value > threshold
        ]
        child = (len(left) / len(labels)) * pure_impurity(left, criterion)
        child += (len(right) / len(labels)) * pure_impurity(right, criterion)
        table.append((threshold, child, parent - child, left, right))
    return table


def pure_best_split(x_values, labels, criterion):
    best = None
    for threshold, child, gain, left, right in pure_table(x_values, labels, criterion):
        if best is None or gain > best[2]:
            best = (threshold, child, gain, left, right)
    return best


def pure_build(x_values, labels, criterion, max_depth, depth=0):
    impurity = pure_impurity(labels, criterion)
    counts = [sum(1 for label in labels if label == c) for c in (0, 1)]
    prediction = 0 if counts[0] >= counts[1] else 1
    node = {
        "prediction": prediction,
        "n_samples": len(labels),
        "impurity": impurity,
        "depth": depth,
        "threshold": None,
        "left": None,
        "right": None,
    }
    if depth >= max_depth or impurity == 0.0:
        return node
    split = pure_best_split(x_values, labels, criterion)
    if split is None or split[2] <= 0.0:
        return node
    threshold = split[0]
    left_mask = [value <= threshold for value in x_values]
    left_x = [value for value, keep in zip(x_values, left_mask, strict=True) if keep]
    left_y = [label for label, keep in zip(labels, left_mask, strict=True) if keep]
    right_x = [value for value, keep in zip(x_values, left_mask, strict=True) if not keep]
    right_y = [label for label, keep in zip(labels, left_mask, strict=True) if not keep]
    node["threshold"] = threshold
    node["left"] = pure_build(left_x, left_y, criterion, max_depth, depth + 1)
    node["right"] = pure_build(right_x, right_y, criterion, max_depth, depth + 1)
    return node


def pure_predict(node, value):
    while node["threshold"] is not None:
        node = node["left"] if value <= node["threshold"] else node["right"]
    return node["prediction"]


def pure_depth(node):
    if node["threshold"] is None:
        return node["depth"]
    return max(pure_depth(node["left"]), pure_depth(node["right"]))


def pure_leaves(node):
    if node["threshold"] is None:
        return 1
    return pure_leaves(node["left"]) + pure_leaves(node["right"])


def check_pure():
    np.testing.assert_allclose(
        [row[0] for row in pure_table(X, Y, "gini")],
        [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[2] for row in pure_table(X, Y, "gini")],
        ROOT_GINI_GAIN,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[2] for row in pure_table(X, Y, "entropy")],
        ROOT_INFO_GAIN,
        rtol=RTOL,
        atol=ATOL,
    )

    right_x = [value for value in X if value > 2.5]
    right_y = [label for value, label in zip(X, Y, strict=True) if value > 2.5]
    np.testing.assert_allclose(
        [row[2] for row in pure_table(right_x, right_y, "gini")],
        RIGHT_GINI_GAIN,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        [row[2] for row in pure_table(right_x, right_y, "entropy")],
        RIGHT_INFO_GAIN,
        rtol=RTOL,
        atol=ATOL,
    )

    for criterion, root_gain, right_gain in (
        ("gini", 1.0 / 6.0, 0.04444444444444445),
        ("entropy", 0.31127812445913283, 0.109170338675599),
    ):
        root = pure_best_split(X, Y, criterion)
        right = pure_best_split(right_x, right_y, criterion)
        assert root is not None and right is not None
        np.testing.assert_allclose(root[0], 2.5, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(root[2], root_gain, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(right[0], 3.5, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(right[2], right_gain, rtol=RTOL, atol=ATOL)

        tree = pure_build(X, Y, criterion, max_depth=2)
        assert tree["threshold"] == 2.5
        assert tree["left"]["threshold"] is None
        assert tree["left"]["prediction"] == 0
        assert tree["right"]["threshold"] == 3.5
        assert tree["right"]["left"]["prediction"] == 1
        assert tree["right"]["right"]["prediction"] == 1
        assert pure_depth(tree) == 2
        assert pure_leaves(tree) == 3
        predictions = [pure_predict(tree, value) for value in X]
        assert predictions == [0, 0, 1, 1, 1, 1, 1, 1]
        probes = [pure_predict(tree, value) for value in PROBES]
        assert probes == [0, 1, 1, 1]

    print("PASS: independent pure-Python gains, thresholds, tree, and probes.")


def check_sklearn():
    import sklearn

    if sklearn.__version__ != "1.5.1":
        raise RuntimeError(
            "The frozen cross-check targets scikit-learn 1.5.1; "
            f"found {sklearn.__version__}"
        )

    X_array = np.asarray(X, dtype=np.float64).reshape(-1, 1)
    y_array = np.asarray(Y, dtype=np.int64)
    probes = np.asarray(PROBES, dtype=np.float64).reshape(-1, 1)

    for criterion in ("gini", "entropy"):
        model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=2,
            min_samples_leaf=1,
            random_state=0,
        ).fit(X_array, y_array)
        np.testing.assert_array_equal(
            model.predict(X_array),
            np.array([0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64),
        )
        np.testing.assert_array_equal(
            model.predict(probes),
            np.array([0, 1, 1, 1], dtype=np.int64),
        )
        assert model.get_depth() == 2
        assert model.get_n_leaves() == 3
        thresholds = model.tree_.threshold[model.tree_.threshold >= 0.0]
        np.testing.assert_allclose(
            thresholds,
            np.array([2.5, 3.5]),
            rtol=RTOL,
            atol=ATOL,
        )

    print("PASS: scikit-learn 1.5.1 tree thresholds, outputs, depth, leaves.")


def main():
    check_pure()
    check_sklearn()


if __name__ == "__main__":
    main()
