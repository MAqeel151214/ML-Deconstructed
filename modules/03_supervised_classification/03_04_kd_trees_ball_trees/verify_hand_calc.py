"""Deterministic W3 checks for the frozen 03.04 KD/ball-tree example."""

from __future__ import annotations

import numpy as np

from w3_implementation import (
    BallNode,
    KDNode,
    balltree_nearest,
    build_balltree,
    build_kdtree,
    brute_force_nearest,
    kdtree_nearest,
)


X_TRAIN = np.array(
    [
        [2.0, 3.0],  # A
        [5.0, 4.0],  # B
        [9.0, 6.0],  # C
        [4.0, 7.0],  # D
        [8.0, 1.0],  # E
        [7.0, 2.0],  # F
        [3.0, 6.0],  # G
        [1.0, 8.0],  # H
    ],
    dtype=np.float64,
)
Y_TRAIN = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.float64)
X_QUERY = np.array([5.0, 5.0], dtype=np.float64)
ALL_INDICES = np.arange(X_TRAIN.shape[0], dtype=np.int64)
ATOL = 1e-12


EXPECTED_KD_SPLITS = {
    "root": (0, 4.0),
    "root.L": (1, 6.0),
    "root.L.L": (0, 2.0),
    "root.L.R": (0, 1.0),
    "root.R": (1, 2.0),
    "root.R.L": (0, 7.0),
    "root.R.R": (0, 5.0),
}
EXPECTED_KD_LEAVES = {
    "root.L.L.L": (0,),
    "root.L.L.R": (6,),
    "root.L.R.L": (7,),
    "root.L.R.R": (3,),
    "root.R.L.L": (5,),
    "root.R.L.R": (4,),
    "root.R.R.L": (1,),
    "root.R.R.R": (2,),
}
EXPECTED_BALL_CENTRES = {
    "root": (4.875, 4.625),
    "root.L": (2.5, 6.0),
    "root.L.L": (2.5, 4.5),
    "root.L.R": (2.5, 7.5),
    "root.R": (7.25, 3.25),
    "root.R.L": (7.0, 5.0),
    "root.R.R": (7.5, 1.5),
}
EXPECTED_BALL_RADII = {
    "root": np.sqrt(26.40625),
    "root.L": np.sqrt(9.25),
    "root.L.L": np.sqrt(2.5),
    "root.L.R": np.sqrt(2.5),
    "root.R": np.sqrt(10.625),
    "root.R.L": np.sqrt(5.0),
    "root.R.R": np.sqrt(0.5),
}
EXPECTED_BALL_LEAVES = {
    "root.L.L.L": (0,),
    "root.L.L.R": (6,),
    "root.L.R.L": (3,),
    "root.L.R.R": (7,),
    "root.R.L.L": (1,),
    "root.R.L.R": (2,),
    "root.R.R.L": (4,),
    "root.R.R.R": (5,),
}


def _check_kd_structure(
    node: KDNode,
    path: str = "root",
) -> tuple[int, int, int, list[int]]:
    if node.axis is None:
        assert node.left is None and node.right is None
        assert node.split_value is None
        assert path in EXPECTED_KD_LEAVES
        assert tuple(node.indices.tolist()) == EXPECTED_KD_LEAVES[path]
        np.testing.assert_array_equal(node.points, X_TRAIN[node.indices])
        return 0, 1, 0, node.indices.tolist()

    assert path in EXPECTED_KD_SPLITS
    expected_axis, expected_split = EXPECTED_KD_SPLITS[path]
    assert node.axis == expected_axis
    assert node.split_value == expected_split
    assert node.left is not None and node.right is not None
    assert node.indices.size == node.points.shape[0]
    np.testing.assert_array_equal(node.points, X_TRAIN[node.indices])
    left = _check_kd_structure(node.left, f"{path}.L")
    right = _check_kd_structure(node.right, f"{path}.R")
    return (
        1 + left[0] + right[0],
        left[1] + right[1],
        1 + max(left[2], right[2]),
        left[3] + right[3],
    )


def _check_ball_structure(
    node: BallNode,
    path: str = "root",
) -> tuple[int, int, int, list[int]]:
    if path in EXPECTED_BALL_CENTRES:
        np.testing.assert_allclose(
            node.centroid,
            EXPECTED_BALL_CENTRES[path],
            rtol=0.0,
            atol=ATOL,
        )
        np.testing.assert_allclose(
            node.radius,
            EXPECTED_BALL_RADII[path],
            rtol=0.0,
            atol=ATOL,
        )
    else:
        assert path in EXPECTED_BALL_LEAVES
        assert node.left is None and node.right is None
        assert tuple(node.indices.tolist()) == EXPECTED_BALL_LEAVES[path]
        np.testing.assert_array_equal(node.centroid, X_TRAIN[node.indices[0]])
        assert node.radius == 0.0
        np.testing.assert_array_equal(node.points, X_TRAIN[node.indices])
        return 0, 1, 0, node.indices.tolist()

    assert node.left is not None and node.right is not None
    assert node.indices.size == node.points.shape[0]
    np.testing.assert_array_equal(node.points, X_TRAIN[node.indices])
    left = _check_ball_structure(node.left, f"{path}.L")
    right = _check_ball_structure(node.right, f"{path}.R")
    return (
        1 + left[0] + right[0],
        left[1] + right[1],
        1 + max(left[2], right[2]),
        left[3] + right[3],
    )


def _check_ball_containment(node: BallNode) -> None:
    distances = np.linalg.norm(node.points - node.centroid, axis=1)
    assert np.all(distances <= node.radius + ATOL)
    if node.left is not None:
        assert node.right is not None
        _check_ball_containment(node.left)
        _check_ball_containment(node.right)


def _check_invalid_inputs() -> None:
    empty_matrix = np.empty((0, 2), dtype=np.float64)
    with np.testing.assert_raises(ValueError):
        build_kdtree(empty_matrix, np.array([], dtype=np.int64))
    with np.testing.assert_raises(ValueError):
        build_balltree(empty_matrix, np.array([], dtype=np.int64))
    with np.testing.assert_raises(ValueError):
        build_kdtree(X_TRAIN, np.array([], dtype=np.int64))
    with np.testing.assert_raises(ValueError):
        build_balltree(X_TRAIN, np.array([0, 0], dtype=np.int64))
    with np.testing.assert_raises(ValueError):
        build_kdtree(X_TRAIN, np.array([X_TRAIN.shape[0]], dtype=np.int64))
    with np.testing.assert_raises(ValueError):
        build_balltree(X_TRAIN, ALL_INDICES, leaf_size=0)
    with np.testing.assert_raises(TypeError):
        build_kdtree(X_TRAIN, ALL_INDICES, depth=1.5)
    with np.testing.assert_raises(ValueError):
        build_balltree(np.array([[1.0, np.nan]]), np.array([0], dtype=np.int64))
    with np.testing.assert_raises(ValueError):
        build_kdtree(np.array([[1.0 + 1.0j, 2.0]]), np.array([0]))
    with np.testing.assert_raises(ValueError):
        brute_force_nearest(X_TRAIN, np.array([1.0]))
    with np.testing.assert_raises(ValueError):
        brute_force_nearest(X_TRAIN, np.array([np.inf, 1.0]))
    with np.testing.assert_raises(ValueError):
        kdtree_nearest(build_kdtree(X_TRAIN, ALL_INDICES), np.array([1.0]))
    with np.testing.assert_raises(ValueError):
        balltree_nearest(build_balltree(X_TRAIN, ALL_INDICES), np.array([1.0]))
    with np.testing.assert_raises(ValueError):
        brute_force_nearest(
            np.array([[1e308, 1e308]], dtype=np.float64),
            np.array([-1e308, -1e308], dtype=np.float64),
        )


def _check_single_point_trees() -> None:
    single_point = np.array([[2.0, 3.0]], dtype=np.float64)
    single_index = np.array([0], dtype=np.int64)
    query = np.array([3.0, 3.0], dtype=np.float64)

    kd_root = build_kdtree(single_point, single_index)
    assert kd_root.axis is None and kd_root.left is None and kd_root.right is None
    kd_point, kd_distance, kd_index, kd_visits = kdtree_nearest(kd_root, query)
    np.testing.assert_array_equal(kd_point, single_point[0])
    assert kd_distance == 1.0 and kd_index == 0 and kd_visits == 1

    ball_root = build_balltree(single_point, single_index)
    assert ball_root.left is None and ball_root.right is None
    ball_point, ball_distance, ball_index, ball_visits = balltree_nearest(
        ball_root,
        query,
    )
    np.testing.assert_array_equal(ball_point, single_point[0])
    assert ball_distance == 1.0 and ball_index == 0 and ball_visits == 1


def _check_unsplittable_duplicate_points() -> None:
    duplicate_points = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    duplicate_indices = np.array([0, 1], dtype=np.int64)
    query = np.array([1.0, 1.0], dtype=np.float64)

    kd_root = build_kdtree(duplicate_points, duplicate_indices, leaf_size=1)
    kd_point, kd_distance, kd_index, kd_visits = kdtree_nearest(kd_root, query)
    np.testing.assert_array_equal(kd_point, duplicate_points[0])
    assert kd_distance == 0.0 and kd_index == 0 and kd_visits == 1

    ball_root = build_balltree(duplicate_points, duplicate_indices, leaf_size=1)
    ball_point, ball_distance, ball_index, ball_visits = balltree_nearest(
        ball_root,
        query,
    )
    np.testing.assert_array_equal(ball_point, duplicate_points[0])
    assert ball_distance == 0.0 and ball_index == 0 and ball_visits == 1


def main() -> None:
    kd_root = build_kdtree(X_TRAIN, ALL_INDICES)
    kd_internal, kd_leaves, kd_depth, kd_leaf_indices = _check_kd_structure(kd_root)
    assert kd_internal == 7 and kd_leaves == 8 and kd_depth == 3
    assert sorted(kd_leaf_indices) == ALL_INDICES.tolist()

    ball_root = build_balltree(X_TRAIN, ALL_INDICES)
    ball_internal, ball_leaves, ball_depth, ball_leaf_indices = _check_ball_structure(
        ball_root
    )
    assert ball_internal == 7 and ball_leaves == 8 and ball_depth == 3
    assert sorted(ball_leaf_indices) == ALL_INDICES.tolist()
    _check_ball_containment(ball_root)

    kd_point, kd_distance, kd_index, kd_visited = kdtree_nearest(kd_root, X_QUERY)
    ball_point, ball_distance, ball_index, ball_visited = balltree_nearest(
        ball_root,
        X_QUERY,
    )
    brute_point, brute_distance, brute_index = brute_force_nearest(X_TRAIN, X_QUERY)

    for point in (kd_point, ball_point, brute_point):
        np.testing.assert_array_equal(point, X_TRAIN[1])
        assert point.dtype == np.float64
    for distance in (kd_distance, ball_distance, brute_distance):
        np.testing.assert_allclose(distance, 1.0, rtol=0.0, atol=ATOL)
    assert (kd_index, ball_index, brute_index) == (1, 1, 1)
    assert (kd_visited, ball_visited) == (5, 7)
    assert Y_TRAIN[kd_index] == Y_TRAIN[ball_index] == Y_TRAIN[brute_index] == 0.0

    _check_invalid_inputs()
    _check_single_point_trees()
    _check_unsplittable_duplicate_points()
    print("PASS: frozen KD-tree, ball-tree, brute-force, and validation checks.")


if __name__ == "__main__":
    main()
