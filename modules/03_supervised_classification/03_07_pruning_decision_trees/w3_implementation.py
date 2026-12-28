"""Teaching implementation for 03.07 — pruning decision trees.

The model is deliberately small: binary labels, one numeric feature,
midpoint thresholds, deterministic growth, normalized Gini risk, and
minimal cost-complexity pruning. It is a teaching model, not a
general-purpose decision-tree library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as _np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[_np.float64]
LabelArray = NDArray[_np.int64]


@dataclass(frozen=True, slots=True)
class TreeNode:
    """A fitted node; threshold is None for a leaf."""

    prediction: int
    n_samples: int
    impurity: float
    depth: int
    threshold: float | None = None
    gain: float = 0.0
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.threshold is None


@dataclass(frozen=True, slots=True)
class PruningPath:
    """A cost-complexity path with the tree at each breakpoint."""

    alphas: FloatArray
    impurities: FloatArray
    leaf_counts: tuple[int, ...]
    thresholds: tuple[tuple[float, ...], ...]
    trees: tuple[TreeNode, ...]


def _validate_labels(labels_value: ArrayLike) -> LabelArray:
    raw = _np.asarray(labels_value)
    if raw.ndim != 1:
        raise ValueError("labels must be a 1-D array")
    if raw.size == 0:
        raise ValueError("labels must contain at least one value")
    if _np.iscomplexobj(raw):
        raise ValueError("labels must contain real integer class labels")
    if not _np.issubdtype(raw.dtype, _np.integer):
        raise TypeError("labels must contain integer class labels")
    labels = _np.asarray(raw, dtype=_np.int64)
    if not _np.all((labels >= 0) & (labels <= 1)):
        raise ValueError("labels must contain only binary labels 0 and 1")
    return labels


def _validate_training_data(
    X_value: ArrayLike,
    y_value: ArrayLike,
) -> tuple[FloatArray, LabelArray]:
    raw_X = _np.asarray(X_value)
    if _np.iscomplexobj(raw_X):
        raise ValueError("X must contain real values")
    X = _np.asarray(raw_X, dtype=_np.float64)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array with shape (n_samples, 1)")
    if X.shape[0] == 0:
        raise ValueError("X must contain at least one training row")
    if X.shape[1] != 1:
        raise ValueError("03.07 teaches a one-feature tree; X must have one column")
    if not _np.all(_np.isfinite(X)):
        raise ValueError("X must contain only finite values")

    y = _validate_labels(y_value)
    if y.shape[0] != X.shape[0]:
        raise ValueError("y length must match the number of rows in X")
    return X, y


def _validate_limit(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or None")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _validate_min_samples_leaf(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("min_samples_leaf must be an integer")
    if value < 1:
        raise ValueError("min_samples_leaf must be at least 1")
    return value


def gini_impurity(labels_value: ArrayLike) -> float:
    """Return Gini impurity for a non-empty binary label vector."""

    labels = _validate_labels(labels_value)
    probabilities = _np.bincount(labels, minlength=2) / labels.size
    return float(1.0 - _np.sum(probabilities**2))


def _majority_label(labels: LabelArray) -> int:
    counts = _np.bincount(labels, minlength=2)
    return int(_np.argmax(counts))


def _candidate_thresholds(x_values: FloatArray) -> FloatArray:
    unique = _np.unique(x_values)
    if unique.size < 2:
        return _np.empty(0, dtype=_np.float64)
    return (unique[:-1] + unique[1:]) / 2.0


def build_tree(
    X_value: ArrayLike,
    y_value: ArrayLike,
    *,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    _depth: int = 0,
) -> TreeNode:
    """Fit a deterministic binary tree with optional pre-pruning limits.

    A node stops when it is pure, reaches ``max_depth``, has fewer than two
    distinct feature values, has no legal split under ``min_samples_leaf``,
    or has no strictly positive gain.
    """

    max_depth = _validate_limit(max_depth, "max_depth")
    min_samples_leaf = _validate_min_samples_leaf(min_samples_leaf)
    X, y = _validate_training_data(X_value, y_value)
    impurity = gini_impurity(y)
    prediction = _majority_label(y)
    leaf = TreeNode(
        prediction=prediction,
        n_samples=int(y.size),
        impurity=float(impurity),
        depth=_depth,
    )

    if (
        impurity == 0.0
        or _np.unique(y).size == 1
        or (max_depth is not None and _depth >= max_depth)
    ):
        return leaf

    thresholds = _candidate_thresholds(X[:, 0])
    if thresholds.size == 0:
        return leaf

    best_threshold = None
    best_gain = None
    for threshold in thresholds:
        left_mask = X[:, 0] <= threshold
        right_mask = ~left_mask
        if int(left_mask.sum()) < min_samples_leaf:
            continue
        if int(right_mask.sum()) < min_samples_leaf:
            continue
        left = y[left_mask]
        right = y[right_mask]
        child_impurity = (
            left.size / y.size * gini_impurity(left)
            + right.size / y.size * gini_impurity(right)
        )
        gain = float(impurity - child_impurity)
        if best_gain is None or gain > best_gain + 1e-15:
            best_gain = gain
            best_threshold = float(threshold)

    if best_threshold is None or best_gain is None or best_gain <= 0.0:
        return leaf

    left_mask = X[:, 0] <= best_threshold
    left = build_tree(
        X[left_mask],
        y[left_mask],
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        _depth=_depth + 1,
    )
    right = build_tree(
        X[~left_mask],
        y[~left_mask],
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        _depth=_depth + 1,
    )
    return TreeNode(
        prediction=prediction,
        n_samples=int(y.size),
        impurity=float(impurity),
        depth=_depth,
        threshold=best_threshold,
        gain=float(best_gain),
        left=left,
        right=right,
    )


def predict(tree: TreeNode, X_query_value: ArrayLike) -> LabelArray:
    """Predict labels by routing each row through the threshold tests."""

    if not isinstance(tree, TreeNode):
        raise TypeError("tree must be a TreeNode")
    raw_X = _np.asarray(X_query_value)
    if _np.iscomplexobj(raw_X):
        raise ValueError("X_query must contain real values")
    X_query = _np.asarray(raw_X, dtype=_np.float64)
    if X_query.ndim == 1:
        X_query = X_query.reshape(1, -1)
    if X_query.ndim != 2:
        raise ValueError("X_query must be a 1-D or 2-D array")
    if X_query.shape[0] == 0:
        raise ValueError("X_query must contain at least one query")
    if X_query.shape[1] != 1:
        raise ValueError("X_query must have exactly one feature")
    if not _np.all(_np.isfinite(X_query)):
        raise ValueError("X_query must contain only finite values")

    predictions = _np.empty(X_query.shape[0], dtype=_np.int64)
    for row_index, value in enumerate(X_query[:, 0]):
        node = tree
        while node.threshold is not None:
            node = node.left if value <= node.threshold else node.right
        predictions[row_index] = node.prediction
    return predictions


def leaves(tree: TreeNode) -> tuple[TreeNode, ...]:
    """Return leaves in left-to-right order."""

    if not isinstance(tree, TreeNode):
        raise TypeError("tree must be a TreeNode")
    if tree.is_leaf:
        return (tree,)
    return leaves(tree.left) + leaves(tree.right)


def internal_nodes(tree: TreeNode) -> tuple[TreeNode, ...]:
    """Return internal nodes in preorder."""

    if not isinstance(tree, TreeNode):
        raise TypeError("tree must be a TreeNode")
    if tree.is_leaf:
        return ()
    return (tree,) + internal_nodes(tree.left) + internal_nodes(tree.right)


def leaf_count(tree: TreeNode) -> int:
    """Return the number of leaves."""

    return len(leaves(tree))


def tree_depth(tree: TreeNode) -> int:
    """Return the maximum leaf depth; a stump has depth 0."""

    return max(node.depth for node in leaves(tree))


def node_risk(node: TreeNode, total_n: int) -> float:
    """Return normalized node risk ``(n_t / N) * G(t)``."""

    if not isinstance(node, TreeNode):
        raise TypeError("node must be a TreeNode")
    if not isinstance(total_n, int) or isinstance(total_n, bool):
        raise TypeError("total_n must be an integer")
    if total_n < 1:
        raise ValueError("total_n must be positive")
    return float(node.n_samples / total_n * node.impurity)


def subtree_risk(node: TreeNode, total_n: int) -> float:
    """Return normalized leaf risk for the subtree rooted at ``node``."""

    return float(sum(node_risk(leaf, total_n) for leaf in leaves(node)))


def tree_risk(tree: TreeNode) -> float:
    """Return normalized leaf risk for a fitted tree."""

    if not isinstance(tree, TreeNode):
        raise TypeError("tree must be a TreeNode")
    return subtree_risk(tree, tree.n_samples)


def effective_alpha(node: TreeNode, total_n: int) -> float:
    """Return the weakest-link alpha for an internal node."""

    if not isinstance(node, TreeNode):
        raise TypeError("node must be a TreeNode")
    if node.is_leaf:
        raise ValueError("a leaf has no effective alpha")
    leaves_in_subtree = leaf_count(node)
    return float(
        (node_risk(node, total_n) - subtree_risk(node, total_n))
        / (leaves_in_subtree - 1)
    )


def find_weakest_link(tree: TreeNode) -> tuple[TreeNode, float] | None:
    """Return the internal node with the smallest effective alpha."""

    if not isinstance(tree, TreeNode):
        raise TypeError("tree must be a TreeNode")
    candidates = internal_nodes(tree)
    if not candidates:
        return None
    weakest = min(candidates, key=lambda node: effective_alpha(node, tree.n_samples))
    return weakest, effective_alpha(weakest, tree.n_samples)


def prune_to_alpha(tree: TreeNode, alpha: float) -> TreeNode:
    """Collapse every internal node whose effective alpha is at most alpha."""

    if not isinstance(tree, TreeNode):
        raise TypeError("tree must be a TreeNode")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise TypeError("alpha must be a real number")
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    if alpha < 0.0:
        raise ValueError("alpha must be nonnegative")

    total_n = tree.n_samples

    def recurse(node: TreeNode) -> TreeNode:
        if node.is_leaf:
            return node
        if effective_alpha(node, total_n) <= alpha + 1e-15:
            return TreeNode(
                prediction=node.prediction,
                n_samples=node.n_samples,
                impurity=node.impurity,
                depth=node.depth,
            )
        return TreeNode(
            prediction=node.prediction,
            n_samples=node.n_samples,
            impurity=node.impurity,
            depth=node.depth,
            threshold=node.threshold,
            gain=node.gain,
            left=recurse(node.left),
            right=recurse(node.right),
        )

    return recurse(tree)


def cost_complexity_path(
    X_value: ArrayLike,
    y_value: ArrayLike,
) -> PruningPath:
    """Return the minimal cost-complexity path from the full tree to a stump."""

    full_tree = build_tree(X_value, y_value)
    total_n = full_tree.n_samples
    trees = [full_tree]
    alphas = [0.0]
    impurities = [tree_risk(full_tree)]

    current = full_tree
    while not current.is_leaf:
        weakest = min(
            internal_nodes(current),
            key=lambda node: effective_alpha(node, total_n),
        )
        alpha = effective_alpha(weakest, total_n)
        current = prune_to_alpha(current, alpha)
        trees.append(current)
        alphas.append(alpha)
        impurities.append(tree_risk(current))

    return PruningPath(
        alphas=_np.asarray(alphas, dtype=_np.float64),
        impurities=_np.asarray(impurities, dtype=_np.float64),
        leaf_counts=tuple(leaf_count(tree) for tree in trees),
        thresholds=tuple(
            tuple(float(node.threshold) for node in internal_nodes(tree))
            for tree in trees
        ),
        trees=tuple(trees),
    )
