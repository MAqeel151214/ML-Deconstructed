"""Independent W4 verification for 03.07 pruning decision trees.

The pure-Python pathway does not import the W3 implementation.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.tree import DecisionTreeClassifier


X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
Y = [0, 0, 0, 1, 1, 1, 1, 0, 1, 1]
X_VAL = [2.0, 6.0, 8.2, 9.5]
Y_VAL = [0, 1, 1, 1]
PROBES = [3.5, 3.6, 7.5, 8.0, 8.5, 8.6]
RTOL = 1e-12
ATOL = 1e-12


def gini(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    p1 = sum(1 for label in labels if label == 1) / n
    p0 = 1.0 - p1
    return 1.0 - p0 * p0 - p1 * p1


def majority(labels):
    ones = sum(1 for label in labels if label == 1)
    return 1 if ones >= len(labels) - ones else 0


class Node:
    def __init__(self, indices, threshold=None, left=None, right=None,
                 prediction=None):
        self.indices = indices
        self.threshold = threshold
        self.left = left
        self.right = right
        self.prediction = prediction

    @property
    def is_leaf(self):
        return self.threshold is None


def candidate_thresholds(values):
    unique = sorted(set(values))
    return [(left + right) / 2.0 for left, right in zip(unique[:-1], unique[1:], strict=True)]


def build(indices, max_depth=None, min_samples_leaf=1, depth=0):
    labels = [Y[i] for i in indices]
    impurity = gini(labels)
    if (
        impurity == 0.0
        or len(labels) < 2
        or (max_depth is not None and depth >= max_depth)
    ):
        return Node(indices, prediction=majority(labels))

    x_values = [X[i] for i in indices]
    if len(set(x_values)) < 2:
        return Node(indices, prediction=majority(labels))

    best_gain = None
    best_threshold = None
    for threshold in candidate_thresholds(x_values):
        left = [i for i in indices if X[i] <= threshold]
        right = [i for i in indices if X[i] > threshold]
        if len(left) < min_samples_leaf or len(right) < min_samples_leaf:
            continue
        child = (
            len(left) * gini([Y[i] for i in left])
            + len(right) * gini([Y[i] for i in right])
        ) / len(indices)
        gain = impurity - child
        if best_gain is None or gain > best_gain + 1e-15:
            best_gain = gain
            best_threshold = threshold

    if best_threshold is None or best_gain is None or best_gain <= 0.0:
        return Node(indices, prediction=majority(labels))

    left = [i for i in indices if X[i] <= best_threshold]
    right = [i for i in indices if X[i] > best_threshold]
    return Node(
        indices,
        threshold=best_threshold,
        left=build(left, max_depth, min_samples_leaf, depth + 1),
        right=build(right, max_depth, min_samples_leaf, depth + 1),
    )


def leaves(node):
    if node.is_leaf:
        return [node]
    return leaves(node.left) + leaves(node.right)


def internals(node):
    if node.is_leaf:
        return []
    return [node] + internals(node.left) + internals(node.right)


def thresholds(node):
    return [item.threshold for item in internals(node)]


def node_risk(node):
    return len(node.indices) * gini([Y[i] for i in node.indices]) / len(Y)


def tree_risk(node):
    return sum(node_risk(leaf) for leaf in leaves(node))


def alpha_eff(node):
    if node.is_leaf:
        return math.inf
    return (node_risk(node) - tree_risk(node)) / (len(leaves(node)) - 1)


def collapse(node, alpha):
    if node.is_leaf:
        return node
    if alpha_eff(node) <= alpha + 1e-15:
        return Node(node.indices, prediction=majority([Y[i] for i in node.indices]))
    return Node(
        node.indices,
        threshold=node.threshold,
        left=collapse(node.left, alpha),
        right=collapse(node.right, alpha),
    )


def path(root):
    alphas = [0.0]
    risks = [tree_risk(root)]
    current = root
    while not current.is_leaf:
        weakest = min(internals(current), key=alpha_eff)
        alpha = alpha_eff(weakest)
        current = collapse(current, alpha)
        alphas.append(alpha)
        risks.append(tree_risk(current))
    return alphas, risks


def predict_one(node, value):
    while not node.is_leaf:
        node = node.left if value <= node.threshold else node.right
    return node.prediction


def predict(node, values):
    return [predict_one(node, value) for value in values]


def accuracy(node, values, labels):
    return sum(
        prediction == truth
        for prediction, truth in zip(predict(node, values), labels, strict=True)
    ) / len(labels)


def close(left, right):
    return math.isclose(left, right, rel_tol=RTOL, abs_tol=ATOL)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_pure() -> None:
    root = build(list(range(len(Y))))
    check(thresholds(root) == [3.5, 7.5, 8.5], "full thresholds")
    check(len(leaves(root)) == 4, "full leaves")
    check(len(internals(root)) == 3, "full internal nodes")
    check(close(tree_risk(root), 0.0), "full risk")
    check(predict(root, X) == Y, "full training predictions")
    check(accuracy(root, X, Y) == 1.0, "full training accuracy")
    check(predict(root, X_VAL) == [0, 1, 0, 1], "full validation predictions")
    check(accuracy(root, X_VAL, Y_VAL) == 0.75, "full validation accuracy")

    node_75 = next(item for item in internals(root) if item.threshold == 7.5)
    node_85 = next(item for item in internals(root) if item.threshold == 8.5)
    check(close(alpha_eff(node_75), 3.0 / 35.0), "alpha node 7.5")
    check(close(alpha_eff(node_85), 2.0 / 15.0), "alpha node 8.5")
    check(close(alpha_eff(root), 4.0 / 25.0), "alpha root")
    check(alpha_eff(node_75) < alpha_eff(node_85) < alpha_eff(root), "weakest order")

    alphas, risks = path(root)
    for got, expected in zip(alphas, [0.0, 3.0 / 35.0, 54.0 / 175.0], strict=True):
        check(close(got, expected), "path alpha")
    for got, expected in zip(risks, [0.0, 6.0 / 35.0, 12.0 / 25.0], strict=True):
        check(close(got, expected), "path risk")

    two_leaf = collapse(root, 0.09)
    check(thresholds(two_leaf) == [3.5], "0.09 thresholds")
    check(len(leaves(two_leaf)) == 2, "0.09 leaves")
    check(close(tree_risk(two_leaf), 6.0 / 35.0), "0.09 risk")
    check(predict(two_leaf, X_VAL) == Y_VAL, "0.09 validation")
    check(predict(two_leaf, PROBES) == [0, 1, 1, 1, 1, 1], "0.09 probes")

    stump = collapse(root, 0.31)
    check(stump.is_leaf, "0.31 leaf")
    check(stump.prediction == 1, "0.31 prediction")
    check(close(tree_risk(stump), 12.0 / 25.0), "0.31 risk")
    check(predict(stump, X_VAL) == [1, 1, 1, 1], "0.31 validation")
    check(predict(stump, PROBES) == [1, 1, 1, 1, 1, 1], "0.31 probes")

    depth1 = build(list(range(len(Y))), max_depth=1)
    check(thresholds(depth1) == [3.5], "depth1 thresholds")
    check(close(tree_risk(depth1), 6.0 / 35.0), "depth1 risk")

    depth2 = build(list(range(len(Y))), max_depth=2)
    check(thresholds(depth2) == [3.5, 7.5], "depth2 thresholds")
    check(len(leaves(depth2)) == 3, "depth2 leaves")
    check(close(tree_risk(depth2), 2.0 / 15.0), "depth2 risk")
    check(predict(depth2, PROBES) == [0, 1, 1, 1, 1, 1], "depth2 probes")

    leaf2 = build(list(range(len(Y))), min_samples_leaf=2)
    check(thresholds(leaf2) == [3.5, 7.5], "leaf2 thresholds")
    check(len(leaves(leaf2)) == 3, "leaf2 leaves")
    check(close(tree_risk(leaf2), 2.0 / 15.0), "leaf2 risk")
    check(predict(leaf2, PROBES) == predict(depth2, PROBES), "pre-pruning probe equality")

    check(predict(root, PROBES) == [0, 1, 1, 0, 0, 1], "full probes")
    print("PASS: independent full tree, risk, path, selected trees, and probes.")


def check_sklearn() -> None:
    import sklearn

    if sklearn.__version__ != "1.5.1":
        raise RuntimeError(
            "The frozen cross-check targets scikit-learn 1.5.1; "
            f"found {sklearn.__version__}"
        )

    X_array = np.asarray(X, dtype=np.float64).reshape(-1, 1)
    y_array = np.asarray(Y, dtype=np.int64)
    x_val = np.asarray(X_VAL, dtype=np.float64).reshape(-1, 1)
    probes = np.asarray(PROBES, dtype=np.float64).reshape(-1, 1)

    def split_thresholds(model):
        return model.tree_.threshold[model.tree_.feature >= 0]

    full = DecisionTreeClassifier(random_state=0).fit(X_array, y_array)
    np.testing.assert_allclose(
        split_thresholds(full),
        np.array([3.5, 7.5, 8.5]),
        rtol=RTOL,
        atol=ATOL,
    )
    assert full.get_depth() == 3
    assert full.get_n_leaves() == 4
    np.testing.assert_array_equal(full.predict(X_array), y_array)
    np.testing.assert_array_equal(full.predict(x_val), np.array([0, 1, 0, 1]))

    sklearn_path = full.cost_complexity_pruning_path(X_array, y_array)
    np.testing.assert_allclose(
        sklearn_path.ccp_alphas,
        np.array([0.0, 3.0 / 35.0, 54.0 / 175.0]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        sklearn_path.impurities,
        np.array([0.0, 6.0 / 35.0, 12.0 / 25.0]),
        rtol=RTOL,
        atol=ATOL,
    )

    two_leaf = DecisionTreeClassifier(random_state=0, ccp_alpha=0.09).fit(
        X_array, y_array
    )
    np.testing.assert_allclose(
        split_thresholds(two_leaf),
        np.array([3.5]),
        rtol=RTOL,
        atol=ATOL,
    )
    assert two_leaf.get_depth() == 1
    assert two_leaf.get_n_leaves() == 2
    np.testing.assert_array_equal(two_leaf.predict(x_val), np.asarray(Y_VAL))
    np.testing.assert_array_equal(
        two_leaf.predict(probes),
        np.array([0, 1, 1, 1, 1, 1]),
    )

    stump = DecisionTreeClassifier(random_state=0, ccp_alpha=0.31).fit(
        X_array, y_array
    )
    assert stump.get_depth() == 0
    assert stump.get_n_leaves() == 1
    np.testing.assert_array_equal(
        stump.predict(x_val),
        np.array([1, 1, 1, 1]),
    )
    np.testing.assert_array_equal(
        stump.predict(probes),
        np.ones(6, dtype=np.int64),
    )

    for kwargs, expected_thresholds, expected_depth, expected_leaves in (
        ({"max_depth": 1}, [3.5], 1, 2),
        ({"max_depth": 2}, [3.5, 7.5], 2, 3),
        ({"min_samples_leaf": 2}, [3.5, 7.5], 2, 3),
    ):
        model = DecisionTreeClassifier(random_state=0, **kwargs).fit(
            X_array, y_array
        )
        np.testing.assert_allclose(
            split_thresholds(model),
            np.asarray(expected_thresholds, dtype=np.float64),
            rtol=RTOL,
            atol=ATOL,
        )
        assert model.get_depth() == expected_depth
        assert model.get_n_leaves() == expected_leaves
        np.testing.assert_array_equal(
            model.predict(probes),
            np.array([0, 1, 1, 1, 1, 1]),
        )

    print("PASS: scikit-learn 1.5.1 path, selected trees, and pre-pruning trees.")


def main() -> None:
    check_pure()
    check_sklearn()


if __name__ == "__main__":
    main()
