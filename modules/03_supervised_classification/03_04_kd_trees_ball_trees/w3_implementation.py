"""Private W3 teaching implementation for 03.04 — KD-Trees & Ball Trees."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]


@dataclass(slots=True)
class KDNode:
    """One KD-tree split or a leaf containing one or more training points."""

    axis: int | None
    split_value: float | None
    left: KDNode | None
    right: KDNode | None
    points: FloatArray
    indices: IndexArray


@dataclass(slots=True)
class BallNode:
    """One ball-tree bounding ball or a leaf containing training points."""

    centroid: FloatArray
    radius: float
    left: BallNode | None
    right: BallNode | None
    points: FloatArray
    indices: IndexArray


def _as_float64_array(name: str, values: ArrayLike) -> FloatArray:
    """Convert real array-like input to float64 without dropping imaginary parts."""
    raw_values = np.asarray(values)
    if np.iscomplexobj(raw_values):
        raise ValueError(f"{name} must contain real values")
    return np.asarray(raw_values, dtype=np.float64)


def _validated_training_matrix(X_value: ArrayLike) -> FloatArray:
    X = _as_float64_array("X", X_value)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array with shape (n_samples, n_features)")
    if X.shape[0] == 0:
        raise ValueError("X must contain at least one training point")
    if X.shape[1] == 0:
        raise ValueError("X must contain at least one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


def _validated_query(x_q_value: ArrayLike, n_features: int) -> FloatArray:
    x_q = _as_float64_array("x_q", x_q_value)
    if x_q.ndim != 1:
        raise ValueError("x_q must be a 1-D array with shape (n_features,)")
    if x_q.shape[0] != n_features:
        raise ValueError("x_q must have the same number of features as X")
    if not np.all(np.isfinite(x_q)):
        raise ValueError("x_q must contain only finite values")
    return x_q


def _validated_indices(indices_value: ArrayLike, n_samples: int) -> IndexArray:
    raw_indices = np.asarray(indices_value)
    if raw_indices.ndim != 1:
        raise ValueError("indices must be a 1-D array")
    if raw_indices.size == 0:
        raise ValueError("indices must contain at least one training index")
    if not np.issubdtype(raw_indices.dtype, np.integer):
        raise TypeError("indices must contain integers")

    indices = np.asarray(raw_indices, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= n_samples):
        raise ValueError("indices must refer to rows of X")
    if np.unique(indices).size != indices.size:
        raise ValueError("indices must not contain duplicates")
    return np.sort(indices)


def _validated_leaf_size(leaf_size: int) -> int:
    if isinstance(leaf_size, (bool, np.bool_)) or not isinstance(
        leaf_size, (int, np.integer)
    ):
        raise TypeError("leaf_size must be an integer")
    if leaf_size < 1:
        raise ValueError("leaf_size must be at least 1")
    return int(leaf_size)


def _validated_depth(depth: int) -> int:
    if isinstance(depth, (bool, np.bool_)) or not isinstance(
        depth, (int, np.integer)
    ):
        raise TypeError("depth must be a non-negative integer")
    if depth < 0:
        raise ValueError("depth must be a non-negative integer")
    return int(depth)


def _squared_distances(point: FloatArray, points: FloatArray) -> FloatArray:
    with np.errstate(over="ignore", invalid="ignore"):
        differences = points - point
        squared = np.sum(differences * differences, axis=1, dtype=np.float64)
    if not np.all(np.isfinite(squared)):
        raise ValueError("Computed squared distances must be finite")
    return np.asarray(squared, dtype=np.float64)


def _euclidean_distance(a: FloatArray, b: FloatArray) -> float:
    squared = _squared_distances(a, b.reshape(1, -1))[0]
    return float(np.sqrt(squared))


def _leaf_points(
    points: FloatArray,
    indices: IndexArray,
) -> KDNode:
    return KDNode(
        axis=None,
        split_value=None,
        left=None,
        right=None,
        points=points[indices].copy(),
        indices=indices.copy(),
    )


def build_kdtree(
    X: ArrayLike,
    indices: ArrayLike,
    depth: int = 0,
    leaf_size: int = 1,
) -> KDNode:
    """Build the frozen axis-cycling KD-tree using its lower-median rule.

    The median point belongs to the left child. If all points share the split
    coordinate, a multi-point leaf prevents a non-progressing recursive split.
    """
    X_arr = _validated_training_matrix(X)
    indices_arr = _validated_indices(indices, X_arr.shape[0])
    start_depth = _validated_depth(depth)
    leaf_size_value = _validated_leaf_size(leaf_size)

    def build(current_indices: IndexArray, current_depth: int) -> KDNode:
        points = X_arr[current_indices]
        if current_indices.size <= leaf_size_value:
            return _leaf_points(X_arr, current_indices)

        axis = current_depth % X_arr.shape[1]
        order = np.lexsort((current_indices, points[:, axis]))
        sorted_indices = current_indices[order]
        median_position = (sorted_indices.size - 1) // 2
        split_value = float(X_arr[sorted_indices[median_position], axis])

        left_indices = current_indices[X_arr[current_indices, axis] <= split_value]
        right_indices = current_indices[X_arr[current_indices, axis] > split_value]
        if left_indices.size == 0 or right_indices.size == 0:
            return _leaf_points(X_arr, current_indices)

        return KDNode(
            axis=axis,
            split_value=split_value,
            left=build(left_indices, current_depth + 1),
            right=build(right_indices, current_depth + 1),
            points=points.copy(),
            indices=current_indices.copy(),
        )

    return build(indices_arr, start_depth)


def _leaf_points_ball(
    points: FloatArray,
    indices: IndexArray,
    centroid: FloatArray,
    radius: float,
) -> BallNode:
    return BallNode(
        centroid=centroid.copy(),
        radius=radius,
        left=None,
        right=None,
        points=points[indices].copy(),
        indices=indices.copy(),
    )


def build_balltree(
    X: ArrayLike,
    indices: ArrayLike,
    leaf_size: int = 1,
) -> BallNode:
    """Build the frozen furthest-point projection ball tree.

    Projection ties go right. If a projection split cannot create two
    non-empty children, retain the points in a leaf rather than recurse forever.
    """
    X_arr = _validated_training_matrix(X)
    indices_arr = _validated_indices(indices, X_arr.shape[0])
    leaf_size_value = _validated_leaf_size(leaf_size)

    def build(current_indices: IndexArray) -> BallNode:
        points = X_arr[current_indices]
        with np.errstate(over="ignore", invalid="ignore"):
            centroid = np.mean(points, axis=0, dtype=np.float64)
        if not np.all(np.isfinite(centroid)):
            raise ValueError("Computed ball-tree centroids must be finite")

        squared_from_centroid = _squared_distances(centroid, points)
        radius = float(np.sqrt(np.max(squared_from_centroid)))
        if not np.isfinite(radius):
            raise ValueError("Computed ball-tree radii must be finite")
        if current_indices.size <= leaf_size_value:
            return _leaf_points_ball(X_arr, current_indices, centroid, radius)

        pivot_position = int(np.argmax(squared_from_centroid))
        pivot_index = current_indices[pivot_position]
        pivot = X_arr[pivot_index]
        squared_from_pivot = _squared_distances(pivot, points)
        far_position = int(np.argmax(squared_from_pivot))
        far_index = current_indices[far_position]
        direction = X_arr[far_index] - pivot
        with np.errstate(over="ignore", invalid="ignore"):
            projections = np.sum(
                (points - pivot) * direction,
                axis=1,
                dtype=np.float64,
            )
        if not np.all(np.isfinite(projections)):
            raise ValueError("Computed ball-tree projections must be finite")

        order = np.lexsort((current_indices, projections))
        median_position = current_indices.size // 2
        threshold = projections[order[median_position]]
        left_mask = projections < threshold
        right_mask = projections >= threshold
        left_indices = current_indices[left_mask]
        right_indices = current_indices[right_mask]
        if left_indices.size == 0 or right_indices.size == 0:
            return _leaf_points_ball(
                X_arr,
                current_indices,
                centroid,
                radius,
            )

        return BallNode(
            centroid=centroid.copy(),
            radius=radius,
            left=build(left_indices),
            right=build(right_indices),
            points=points.copy(),
            indices=current_indices.copy(),
        )

    return build(indices_arr)


def _consider_leaf_points(
    x_q: FloatArray,
    points: FloatArray,
    indices: IndexArray,
    best_distance: float,
    best_point: FloatArray | None,
    best_index: int | None,
) -> tuple[float, FloatArray | None, int | None]:
    for point, index in zip(points, indices, strict=True):
        distance = _euclidean_distance(x_q, point)
        if distance < best_distance:
            best_distance = distance
            best_point = point.copy()
            best_index = int(index)
    return best_distance, best_point, best_index


def _validated_tree_query(
    node: KDNode | BallNode,
    x_q_value: ArrayLike,
) -> FloatArray:
    if not isinstance(node, (KDNode, BallNode)):
        raise TypeError("node must be a KDNode or BallNode")
    if node.points.ndim != 2 or node.points.shape[0] == 0:
        raise ValueError("tree node must contain at least one training point")
    if node.points.shape[1] == 0:
        raise ValueError("tree node must contain at least one feature")
    if not np.all(np.isfinite(node.points)):
        raise ValueError("tree node points must be finite")
    return _validated_query(x_q_value, node.points.shape[1])


def kdtree_nearest(
    node: KDNode,
    x_q: ArrayLike,
) -> tuple[FloatArray, float, int, int]:
    """Return the exact nearest point using plane-bound backtracking.

    Equal-distance candidates retain the first one encountered during the
    deterministic near-child-first traversal. Pruning uses the frozen
    ``plane_distance >= best_distance`` convention.
    """
    if not isinstance(node, KDNode):
        raise TypeError("node must be a KDNode")
    query = _validated_tree_query(node, x_q)
    best_distance = float("inf")
    best_point: FloatArray | None = None
    best_index: int | None = None
    nodes_visited = 0

    def search(current: KDNode) -> None:
        nonlocal best_distance, best_point, best_index, nodes_visited
        nodes_visited += 1
        if current.axis is None:
            if current.left is not None or current.right is not None:
                raise ValueError("leaf nodes must not have children")
            best_distance, best_point, best_index = _consider_leaf_points(
                query,
                current.points,
                current.indices,
                best_distance,
                best_point,
                best_index,
            )
            return
        if current.left is None or current.right is None or current.split_value is None:
            raise ValueError("internal KD-tree nodes require a split and two children")
        if current.axis < 0 or current.axis >= query.shape[0]:
            raise ValueError("KD-tree split axis is outside the feature dimensions")

        query_coordinate = query[current.axis]
        near, far = (
            (current.left, current.right)
            if query_coordinate <= current.split_value
            else (current.right, current.left)
        )
        search(near)
        with np.errstate(over="ignore", invalid="ignore"):
            plane_distance = float(abs(query_coordinate - current.split_value))
        if not np.isfinite(plane_distance):
            raise ValueError("Computed KD-tree plane distances must be finite")
        if plane_distance < best_distance:
            search(far)

    search(node)
    if best_point is None or best_index is None:
        raise ValueError("KD-tree search did not encounter a training point")
    return best_point, best_distance, best_index, nodes_visited


def balltree_nearest(
    node: BallNode,
    x_q: ArrayLike,
) -> tuple[FloatArray, float, int, int]:
    """Return the exact nearest point using ball-gap branch-and-bound search."""
    if not isinstance(node, BallNode):
        raise TypeError("node must be a BallNode")
    query = _validated_tree_query(node, x_q)
    best_distance = float("inf")
    best_point: FloatArray | None = None
    best_index: int | None = None
    nodes_visited = 0

    def node_gap(current: BallNode) -> float:
        if current.centroid.shape != query.shape or not np.all(
            np.isfinite(current.centroid)
        ):
            raise ValueError("ball-tree centroid must be finite and match x_q")
        if not np.isfinite(current.radius) or current.radius < 0.0:
            raise ValueError("ball-tree radius must be finite and non-negative")
        return _euclidean_distance(query, current.centroid) - current.radius

    def search(current: BallNode) -> None:
        nonlocal best_distance, best_point, best_index, nodes_visited
        nodes_visited += 1
        if current.left is None and current.right is None:
            best_distance, best_point, best_index = _consider_leaf_points(
                query,
                current.points,
                current.indices,
                best_distance,
                best_point,
                best_index,
            )
            return
        if current.left is None or current.right is None:
            raise ValueError("internal ball-tree nodes require two children")

        left_gap = node_gap(current.left)
        right_gap = node_gap(current.right)
        near, far = (
            (current.left, current.right)
            if left_gap <= right_gap
            else (current.right, current.left)
        )
        search(near)

        far_gap = node_gap(far)
        if far_gap < best_distance:
            search(far)

    search(node)
    if best_point is None or best_index is None:
        raise ValueError("ball-tree search did not encounter a training point")
    return best_point, best_distance, best_index, nodes_visited


def brute_force_nearest(
    X_train: ArrayLike,
    x_q: ArrayLike,
) -> tuple[FloatArray, float, int]:
    """Return the nearest training point by exhaustive Euclidean search."""
    X = _validated_training_matrix(X_train)
    query = _validated_query(x_q, X.shape[1])
    squared_distances = _squared_distances(query, X)
    nearest_index = int(np.argmin(squared_distances))
    nearest_distance = float(np.sqrt(squared_distances[nearest_index]))
    return X[nearest_index].copy(), nearest_distance, nearest_index
