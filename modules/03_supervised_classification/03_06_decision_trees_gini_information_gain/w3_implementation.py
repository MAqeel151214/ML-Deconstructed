"""W3 teaching implementation for 03.06 — Gini and information-gain trees.

The implementation is deliberately small: binary labels, one feature, midpoint
thresholds, a declared maximum depth, deterministic gain ties, and majority
leaves. It is a teaching model, not a general-purpose decision-tree library.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as _np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[_np.float64]
LabelArray = NDArray[_np.int64]

_GINI = "gini"
_ENTROPY = "entropy"


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Best split for one node under one impurity criterion."""

    threshold: float
    gain: float
    child_impurity: float
    left_count: int
    right_count: int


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
        raise ValueError("03.06 teaches a one-feature tree; X must have one column")
    if not _np.all(_np.isfinite(X)):
        raise ValueError("X must contain only finite values")

    y = _validate_labels(y_value)
    if y.shape[0] != X.shape[0]:
        raise ValueError("y length must match the number of rows in X")
    return X, y


def _validate_criterion(criterion: str) -> str:
    if criterion not in (_GINI, _ENTROPY):
        raise ValueError("criterion must be 'gini' or 'entropy'")
    return criterion


def gini_impurity(labels_value: ArrayLike) -> float:
    """Return Gini impurity for a non-empty binary label vector."""

    labels = _validate_labels(labels_value)
    probabilities = _np.bincount(labels, minlength=2) / labels.size
    return float(1.0 - _np.sum(probabilities**2))


def entropy_impurity(labels_value: ArrayLike) -> float:
    """Return base-2 Shannon entropy for a non-empty binary label vector."""

    labels = _validate_labels(labels_value)
    probabilities = _np.bincount(labels, minlength=2) / labels.size
    positive = probabilities[probabilities > 0.0]
    return float(-_np.sum(positive * _np.log2(positive)))


def weighted_impurity(
    left_labels_value: ArrayLike,
    right_labels_value: ArrayLike,
    criterion: str = _GINI,
) -> float:
    """Return size-weighted child impurity for a two-way split."""

    _validate_criterion(criterion)
    left = _validate_labels(left_labels_value)
    right = _validate_labels(right_labels_value)
    total = left.size + right.size
    impurity_fn = gini_impurity if criterion == _GINI else entropy_impurity
    return float(
        (left.size / total) * impurity_fn(left)
        + (right.size / total) * impurity_fn(right)
    )


def _candidate_thresholds(x_values: FloatArray) -> FloatArray:
    unique = _np.unique(x_values)
    if unique.size < 2:
        return _np.empty(0, dtype=_np.float64)
    return (unique[:-1] + unique[1:]) / 2.0


def find_best_split(
    X_value: ArrayLike,
    y_value: ArrayLike,
    criterion: str = _GINI,
) -> SplitResult | None:
    """Enumerate midpoint thresholds and return the first strict maximum.

    Candidate thresholds are considered in ascending order. A later threshold
    replaces the current best only when its gain is strictly larger, so an
    exact gain tie keeps the smallest threshold.
    """

    criterion = _validate_criterion(criterion)
    X, y = _validate_training_data(X_value, y_value)
    impurity_fn = gini_impurity if criterion == _GINI else entropy_impurity
    parent_impurity = impurity_fn(y)
    best: SplitResult | None = None

    for threshold in _candidate_thresholds(X[:, 0]):
        left_mask = X[:, 0] <= threshold
        right_mask = ~left_mask
        left = y[left_mask]
        right = y[right_mask]
        if left.size == 0 or right.size == 0:
            continue
        child_impurity = weighted_impurity(left, right, criterion)
        gain = parent_impurity - child_impurity
        if best is None or gain > best.gain:
            best = SplitResult(
                threshold=float(threshold),
                gain=float(gain),
                child_impurity=float(child_impurity),
                left_count=int(left.size),
                right_count=int(right.size),
            )
    return best


def _majority_label(labels: LabelArray) -> int:
    """Return the majority class; an exact tie selects the smallest label."""

    counts = _np.bincount(labels, minlength=2)
    return int(_np.argmax(counts))


def build_tree(
    X_value: ArrayLike,
    y_value: ArrayLike,
    *,
    criterion: str = _GINI,
    max_depth: int = 2,
    depth: int = 0,
) -> TreeNode:
    """Fit a deterministic depth-limited binary tree.

    A node becomes a leaf when it is pure, reaches max_depth, has no candidate
    split, or has no strictly positive gain.
    """

    criterion = _validate_criterion(criterion)
    if not isinstance(max_depth, int) or isinstance(max_depth, bool):
        raise TypeError("max_depth must be an integer")
    if max_depth < 0:
        raise ValueError("max_depth must be nonnegative")
    if not isinstance(depth, int) or isinstance(depth, bool):
        raise TypeError("depth must be an integer")
    if depth < 0:
        raise ValueError("depth must be nonnegative")

    X, y = _validate_training_data(X_value, y_value)
    impurity_fn = gini_impurity if criterion == _GINI else entropy_impurity
    node_impurity = impurity_fn(y)
    prediction = _majority_label(y)

    if depth >= max_depth or node_impurity == 0.0 or _np.unique(y).size == 1:
        return TreeNode(
            prediction=prediction,
            n_samples=int(y.size),
            impurity=float(node_impurity),
            depth=depth,
        )

    split = find_best_split(X, y, criterion)
    if split is None or split.gain <= 0.0:
        return TreeNode(
            prediction=prediction,
            n_samples=int(y.size),
            impurity=float(node_impurity),
            depth=depth,
        )

    left_mask = X[:, 0] <= split.threshold
    left = build_tree(
        X[left_mask],
        y[left_mask],
        criterion=criterion,
        max_depth=max_depth,
        depth=depth + 1,
    )
    right = build_tree(
        X[~left_mask],
        y[~left_mask],
        criterion=criterion,
        max_depth=max_depth,
        depth=depth + 1,
    )
    return TreeNode(
        prediction=prediction,
        n_samples=int(y.size),
        impurity=float(node_impurity),
        depth=depth,
        threshold=split.threshold,
        gain=split.gain,
        left=left,
        right=right,
    )


def predict(tree: TreeNode, X_query_value: ArrayLike) -> LabelArray:
    """Predict labels by routing each row through the fitted threshold tests."""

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


def tree_depth(tree: TreeNode) -> int:
    """Return the maximum leaf depth (a stump has depth 0)."""

    if not isinstance(tree, TreeNode):
        raise TypeError("tree must be a TreeNode")
    if tree.threshold is None:
        return tree.depth
    return max(tree_depth(tree.left), tree_depth(tree.right))


def leaf_count(tree: TreeNode) -> int:
    """Return the number of leaves."""

    if not isinstance(tree, TreeNode):
        raise TypeError("tree must be a TreeNode")
    if tree.threshold is None:
        return 1
    return leaf_count(tree.left) + leaf_count(tree.right)
