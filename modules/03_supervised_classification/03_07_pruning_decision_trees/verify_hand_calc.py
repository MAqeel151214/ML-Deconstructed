"""Deterministic W3 verification for 03.07 pruning decision trees."""

from __future__ import annotations

import math

import numpy as np

from w3_implementation import (
    build_tree,
    cost_complexity_path,
    effective_alpha,
    find_weakest_link,
    gini_impurity,
    internal_nodes,
    leaf_count,
    leaves,
    node_risk,
    predict,
    prune_to_alpha,
    tree_depth,
    tree_risk,
)


RTOL = 1e-12
ATOL = 1e-12

X = np.arange(1.0, 11.0).reshape(-1, 1)
Y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 1], dtype=np.int64)
X_VAL = np.array([[2.0], [6.0], [8.2], [9.5]])
Y_VAL = np.array([0, 1, 1, 1], dtype=np.int64)
PROBES = np.array([[3.5], [3.6], [7.5], [8.0], [8.5], [8.6]])


def threshold_list(tree):
    return [float(node.threshold) for node in internal_nodes(tree)]


def close(left, right):
    return math.isclose(left, right, rel_tol=RTOL, abs_tol=ATOL)


def assert_raises(exception_type, function):
    try:
        function()
    except exception_type:
        return
    raise AssertionError(f"Expected {exception_type.__name__}")


def check_full_tree() -> None:
    tree = build_tree(X, Y)
    assert tree.threshold == 3.5
    assert tree.right is not None and tree.left is not None
    assert tree.left.is_leaf and tree.left.prediction == 0
    assert tree.left.n_samples == 3
    assert tree.right.threshold == 7.5
    assert tree.right.left is not None and tree.right.right is not None
    assert tree.right.left.is_leaf and tree.right.left.prediction == 1
    assert tree.right.left.n_samples == 4
    assert tree.right.right.threshold == 8.5
    assert tree.right.right.left is not None
    assert tree.right.right.right is not None
    assert tree.right.right.left.prediction == 0
    assert tree.right.right.right.prediction == 1

    assert threshold_list(tree) == [3.5, 7.5, 8.5]
    assert tree_depth(tree) == 3
    assert leaf_count(tree) == 4
    assert len(leaves(tree)) == 4

    np.testing.assert_allclose(gini_impurity(Y), 12.0 / 25.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(tree.impurity, 12.0 / 25.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(tree.gain, 54.0 / 175.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(tree.right.impurity, 12.0 / 49.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(tree.right.gain, 8.0 / 147.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        tree.right.right.impurity,
        4.0 / 9.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        tree.right.right.gain,
        4.0 / 9.0,
        rtol=RTOL,
        atol=ATOL,
    )

    np.testing.assert_allclose(tree_risk(tree), 0.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(predict(tree, X), Y)
    np.testing.assert_allclose(
        float(np.mean(predict(tree, X) == Y)),
        1.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(
        predict(tree, X_VAL),
        np.array([0, 1, 0, 1], dtype=np.int64),
    )
    np.testing.assert_allclose(
        float(np.mean(predict(tree, X_VAL) == Y_VAL)),
        0.75,
        rtol=RTOL,
        atol=ATOL,
    )


def check_effective_alpha_and_path() -> None:
    tree = build_tree(X, Y)
    node_75 = next(node for node in internal_nodes(tree) if node.threshold == 7.5)
    node_85 = next(node for node in internal_nodes(tree) if node.threshold == 8.5)

    np.testing.assert_allclose(
        node_risk(node_75, 10),
        6.0 / 35.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        node_risk(node_85, 10),
        2.0 / 15.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        effective_alpha(node_75, 10),
        3.0 / 35.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        effective_alpha(node_85, 10),
        2.0 / 15.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        effective_alpha(tree, 10),
        4.0 / 25.0,
        rtol=RTOL,
        atol=ATOL,
    )

    weakest = find_weakest_link(tree)
    assert weakest is not None
    assert weakest[0].threshold == 7.5
    np.testing.assert_allclose(weakest[1], 3.0 / 35.0, rtol=RTOL, atol=ATOL)

    path = cost_complexity_path(X, Y)
    np.testing.assert_allclose(
        path.alphas,
        np.array([0.0, 3.0 / 35.0, 54.0 / 175.0]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        path.impurities,
        np.array([0.0, 6.0 / 35.0, 12.0 / 25.0]),
        rtol=RTOL,
        atol=ATOL,
    )
    assert path.leaf_counts == (4, 2, 1)
    assert path.thresholds == ((3.5, 7.5, 8.5), (3.5,), ())
    assert len(path.trees) == 3
    np.testing.assert_allclose(tree_risk(path.trees[1]), 6.0 / 35.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(tree_risk(path.trees[2]), 12.0 / 25.0, rtol=RTOL, atol=ATOL)


def check_selected_trees() -> None:
    tree = build_tree(X, Y)

    two_leaf = prune_to_alpha(tree, 0.09)
    assert threshold_list(two_leaf) == [3.5]
    assert leaf_count(two_leaf) == 2
    assert tree_depth(two_leaf) == 1
    np.testing.assert_allclose(tree_risk(two_leaf), 6.0 / 35.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(
        predict(two_leaf, X),
        np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64),
    )
    np.testing.assert_allclose(
        float(np.mean(predict(two_leaf, X) == Y)),
        0.9,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(predict(two_leaf, X_VAL), Y_VAL)
    np.testing.assert_allclose(
        float(np.mean(predict(two_leaf, X_VAL) == Y_VAL)),
        1.0,
        rtol=RTOL,
        atol=ATOL,
    )

    stump = prune_to_alpha(tree, 0.31)
    assert stump.is_leaf
    assert stump.prediction == 1
    assert leaf_count(stump) == 1
    assert tree_depth(stump) == 0
    np.testing.assert_allclose(tree_risk(stump), 12.0 / 25.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(predict(stump, X), np.ones(10, dtype=np.int64))
    np.testing.assert_allclose(
        float(np.mean(predict(stump, X) == Y)),
        0.6,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(predict(stump, X_VAL), np.ones(4, dtype=np.int64))
    np.testing.assert_allclose(
        float(np.mean(predict(stump, X_VAL) == Y_VAL)),
        0.75,
        rtol=RTOL,
        atol=ATOL,
    )

    np.testing.assert_array_equal(
        predict(tree, PROBES),
        np.array([0, 1, 1, 0, 0, 1], dtype=np.int64),
    )
    np.testing.assert_array_equal(
        predict(two_leaf, PROBES),
        np.array([0, 1, 1, 1, 1, 1], dtype=np.int64),
    )
    np.testing.assert_array_equal(
        predict(stump, PROBES),
        np.ones(6, dtype=np.int64),
    )


def check_prepruning() -> None:
    depth1 = build_tree(X, Y, max_depth=1)
    assert threshold_list(depth1) == [3.5]
    assert leaf_count(depth1) == 2
    assert tree_depth(depth1) == 1
    np.testing.assert_allclose(tree_risk(depth1), 6.0 / 35.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        float(np.mean(predict(depth1, X) == Y)),
        0.9,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(predict(depth1, X_VAL), Y_VAL)

    depth2 = build_tree(X, Y, max_depth=2)
    assert threshold_list(depth2) == [3.5, 7.5]
    assert leaf_count(depth2) == 3
    assert tree_depth(depth2) == 2
    np.testing.assert_allclose(tree_risk(depth2), 2.0 / 15.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(
        predict(depth2, X),
        np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64),
    )
    np.testing.assert_array_equal(
        predict(depth2, PROBES),
        np.array([0, 1, 1, 1, 1, 1], dtype=np.int64),
    )

    leaf2 = build_tree(X, Y, min_samples_leaf=2)
    assert threshold_list(leaf2) == [3.5, 7.5]
    assert leaf_count(leaf2) == 3
    assert tree_depth(leaf2) == 2
    np.testing.assert_allclose(tree_risk(leaf2), 2.0 / 15.0, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(predict(leaf2, X), predict(depth2, X))
    np.testing.assert_array_equal(predict(leaf2, PROBES), predict(depth2, PROBES))

    stump0 = build_tree(X, Y, max_depth=0)
    assert stump0.is_leaf and stump0.prediction == 1
    constant = build_tree(np.ones((10, 1)), Y)
    assert constant.is_leaf and constant.prediction == 1


def check_sklearn() -> None:
    from sklearn.tree import DecisionTreeClassifier
    import sklearn

    if sklearn.__version__ != "1.5.1":
        raise RuntimeError(
            "The frozen cross-check targets scikit-learn 1.5.1; "
            f"found {sklearn.__version__}"
        )

    def split_thresholds(model):
        return model.tree_.threshold[model.tree_.feature >= 0]

    full = DecisionTreeClassifier(random_state=0).fit(X, Y)
    np.testing.assert_allclose(
        split_thresholds(full),
        np.array([3.5, 7.5, 8.5]),
        rtol=RTOL,
        atol=ATOL,
    )
    assert full.get_depth() == 3
    assert full.get_n_leaves() == 4
    np.testing.assert_array_equal(full.predict(X), Y)
    np.testing.assert_array_equal(
        full.predict(X_VAL),
        np.array([0, 1, 0, 1], dtype=np.int64),
    )

    sklearn_path = full.cost_complexity_pruning_path(X, Y)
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

    selected_09 = DecisionTreeClassifier(random_state=0, ccp_alpha=0.09).fit(X, Y)
    np.testing.assert_allclose(
        split_thresholds(selected_09),
        np.array([3.5]),
        rtol=RTOL,
        atol=ATOL,
    )
    assert selected_09.get_depth() == 1
    assert selected_09.get_n_leaves() == 2
    np.testing.assert_array_equal(
        selected_09.predict(X),
        np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64),
    )
    np.testing.assert_array_equal(selected_09.predict(X_VAL), Y_VAL)

    selected_31 = DecisionTreeClassifier(random_state=0, ccp_alpha=0.31).fit(X, Y)
    assert selected_31.get_depth() == 0
    assert selected_31.get_n_leaves() == 1
    np.testing.assert_array_equal(selected_31.predict(X), np.ones(10, dtype=np.int64))
    np.testing.assert_array_equal(
        selected_31.predict(X_VAL),
        np.ones(4, dtype=np.int64),
    )

    for kwargs, expected_thresholds, expected_depth, expected_leaves in (
        ({"max_depth": 1}, [3.5], 1, 2),
        ({"max_depth": 2}, [3.5, 7.5], 2, 3),
        ({"min_samples_leaf": 2}, [3.5, 7.5], 2, 3),
    ):
        model = DecisionTreeClassifier(random_state=0, **kwargs).fit(X, Y)
        np.testing.assert_allclose(
            split_thresholds(model),
            np.asarray(expected_thresholds, dtype=np.float64),
            rtol=RTOL,
            atol=ATOL,
        )
        assert model.get_depth() == expected_depth
        assert model.get_n_leaves() == expected_leaves
        np.testing.assert_array_equal(
            model.predict(PROBES),
            np.array([0, 1, 1, 1, 1, 1], dtype=np.int64),
        )

    print(f"scikit-learn: {sklearn.__version__}")


def check_guards() -> None:
    tree = build_tree(X, Y)

    assert_raises(ValueError, lambda: gini_impurity([]))
    assert_raises(TypeError, lambda: gini_impurity([0.0, 1.0]))
    assert_raises(ValueError, lambda: gini_impurity([0, 2]))
    assert_raises(ValueError, lambda: gini_impurity([[0, 1]]))

    assert_raises(ValueError, lambda: build_tree(np.empty((0, 1)), []))
    assert_raises(ValueError, lambda: build_tree(np.ones((10, 2)), Y))
    assert_raises(ValueError, lambda: build_tree(X, Y[:-1]))
    assert_raises(ValueError, lambda: build_tree(X, Y, max_depth=-1))
    assert_raises(TypeError, lambda: build_tree(X, Y, max_depth=2.0))
    assert_raises(ValueError, lambda: build_tree(X, Y, min_samples_leaf=0))
    assert_raises(TypeError, lambda: build_tree(X, Y, min_samples_leaf=1.5))
    assert_raises(ValueError, lambda: build_tree(np.array([[1.0], [np.nan]]), [0, 1]))

    assert_raises(TypeError, lambda: predict(object(), X))
    assert_raises(ValueError, lambda: predict(tree, np.array([[np.nan]])))
    assert_raises(ValueError, lambda: predict(tree, np.empty((0, 1))))
    assert_raises(ValueError, lambda: predict(tree, np.ones((2, 2))))

    assert_raises(ValueError, lambda: effective_alpha(tree.left, 10))
    assert_raises(ValueError, lambda: node_risk(tree, 0))
    assert_raises(TypeError, lambda: node_risk(tree, 10.0))  # type: ignore[arg-type]
    assert_raises(ValueError, lambda: prune_to_alpha(tree, -0.1))
    assert_raises(ValueError, lambda: prune_to_alpha(tree, float("nan")))
    assert_raises(TypeError, lambda: prune_to_alpha(tree, "0.1"))  # type: ignore[arg-type]
    assert find_weakest_link(prune_to_alpha(tree, 0.31)) is None


def main() -> None:
    check_full_tree()
    check_effective_alpha_and_path()
    check_selected_trees()
    check_prepruning()
    check_sklearn()
    check_guards()

    print("PASS: full tree, effective alphas, path, pruned trees, and guards.")
    print("NumPy:", np.__version__)


if __name__ == "__main__":
    main()
