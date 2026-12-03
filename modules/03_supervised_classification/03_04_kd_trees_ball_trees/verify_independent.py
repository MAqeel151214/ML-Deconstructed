"""Independent Python and scikit-learn checks for lesson 03.04.

The pure-Python construction and search below do not import the W3 teaching
implementation. The scikit-learn checks compare query results, not tree shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, sqrt


NAMES = tuple("ABCDEFGH")
POINTS = (
    (2.0, 3.0),
    (5.0, 4.0),
    (9.0, 6.0),
    (4.0, 7.0),
    (8.0, 1.0),
    (7.0, 2.0),
    (3.0, 6.0),
    (1.0, 8.0),
)
LABELS = (0, 0, 1, 0, 1, 1, 0, 1)
QUERY = (5.0, 5.0)
ATOL = 1e-12


def euclidean(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sqrt(sum((left - right) ** 2 for left, right in zip(a, b, strict=True)))


@dataclass
class PureKDNode:
    path: str
    indices: tuple[int, ...]
    axis: int | None = None
    split: float | None = None
    left: PureKDNode | None = None
    right: PureKDNode | None = None


def build_kd(indices: tuple[int, ...], depth: int = 0, path: str = "root") -> PureKDNode:
    if len(indices) == 1:
        return PureKDNode(path=path, indices=indices)
    axis = depth % 2
    ordered = tuple(sorted(indices, key=lambda i: (POINTS[i][axis], i)))
    median_index = ordered[(len(ordered) - 1) // 2]
    split = POINTS[median_index][axis]
    left = tuple(i for i in indices if POINTS[i][axis] <= split)
    right = tuple(i for i in indices if POINTS[i][axis] > split)
    if not left or not right:
        return PureKDNode(path=path, indices=indices)
    return PureKDNode(
        path=path,
        indices=indices,
        axis=axis,
        split=split,
        left=build_kd(left, depth + 1, f"{path}.L"),
        right=build_kd(right, depth + 1, f"{path}.R"),
    )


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


def inspect_kd(node: PureKDNode) -> tuple[dict[str, tuple[int, float]], dict[str, tuple[int, ...]]]:
    splits: dict[str, tuple[int, float]] = {}
    leaves: dict[str, tuple[int, ...]] = {}

    def walk(current: PureKDNode) -> None:
        if current.axis is None:
            leaves[current.path] = current.indices
            return
        assert current.split is not None
        assert current.left is not None and current.right is not None
        splits[current.path] = (current.axis, current.split)
        walk(current.left)
        walk(current.right)

    walk(node)
    return splits, leaves


def search_kd(
    root: PureKDNode,
) -> tuple[int, float, tuple[str, ...], tuple[tuple[str, float, str], ...]]:
    best_distance = float("inf")
    best_index: int | None = None
    visited: list[str] = []
    decisions: list[tuple[str, float, str]] = []

    def search(node: PureKDNode) -> None:
        nonlocal best_distance, best_index
        visited.append(node.path)
        if node.axis is None:
            for index in node.indices:
                distance = euclidean(QUERY, POINTS[index])
                if distance < best_distance:
                    best_distance = distance
                    best_index = index
            return
        assert node.left is not None and node.right is not None and node.split is not None
        go_left = QUERY[node.axis] <= node.split
        near, far = (node.left, node.right) if go_left else (node.right, node.left)
        search(near)
        plane_distance = abs(QUERY[node.axis] - node.split)
        action = "EXPLORE" if plane_distance < best_distance else "PRUNE"
        decisions.append((node.path, plane_distance, action))
        if action == "EXPLORE":
            search(far)

    search(root)
    assert best_index is not None
    return best_index, best_distance, tuple(visited), tuple(decisions)


@dataclass
class PureBallNode:
    path: str
    indices: tuple[int, ...]
    centroid: tuple[float, float]
    radius: float
    pivot: int | None = None
    far: int | None = None
    direction: tuple[float, float] | None = None
    projections: tuple[tuple[int, float], ...] = ()
    threshold: float | None = None
    left: PureBallNode | None = None
    right: PureBallNode | None = None


def build_ball(indices: tuple[int, ...], path: str = "root") -> PureBallNode:
    centroid = tuple(
        sum(POINTS[index][axis] for index in indices) / len(indices)
        for axis in range(2)
    )
    radius = max(euclidean(centroid, POINTS[index]) for index in indices)
    node = PureBallNode(path, indices, centroid, radius)
    if len(indices) == 1:
        return node

    pivot = max(indices, key=lambda index: (euclidean(centroid, POINTS[index]), -index))
    far = max(indices, key=lambda index: (euclidean(POINTS[pivot], POINTS[index]), -index))
    direction = tuple(
        POINTS[far][axis] - POINTS[pivot][axis]
        for axis in range(2)
    )
    projections = tuple(
        (
            index,
            sum(
                (POINTS[index][axis] - POINTS[pivot][axis]) * direction[axis]
                for axis in range(2)
            ),
        )
        for index in indices
    )
    ordered = tuple(sorted(projections, key=lambda pair: (pair[1], pair[0])))
    threshold = ordered[len(ordered) // 2][1]
    left = tuple(index for index, value in projections if value < threshold)
    right = tuple(index for index, value in projections if value >= threshold)
    if not left or not right:
        return node

    node.pivot = pivot
    node.far = far
    node.direction = direction
    node.projections = ordered
    node.threshold = threshold
    node.left = build_ball(left, f"{path}.L")
    node.right = build_ball(right, f"{path}.R")
    return node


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
    "root": sqrt(26.40625),
    "root.L": sqrt(9.25),
    "root.L.L": sqrt(2.5),
    "root.L.R": sqrt(2.5),
    "root.R": sqrt(10.625),
    "root.R.L": sqrt(5.0),
    "root.R.R": sqrt(0.5),
}
EXPECTED_BALL_SPLITS = {
    "root": ("H", "E", 56.0, "ADGH", "BCEF"),
    "root.L": ("A", "H", 18.0, "AG", "DH"),
    "root.L.L": ("A", "G", 10.0, "A", "G"),
    "root.L.R": ("D", "H", 10.0, "D", "H"),
    "root.R": ("C", "E", 22.0, "BC", "EF"),
    "root.R.L": ("B", "C", 20.0, "B", "C"),
    "root.R.R": ("E", "F", 2.0, "E", "F"),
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


def inspect_ball(
    root: PureBallNode,
) -> tuple[
    dict[str, tuple[tuple[float, float], float]],
    dict[str, tuple[str, str, float, str, str]],
    dict[str, tuple[int, ...]],
]:
    centres: dict[str, tuple[tuple[float, float], float]] = {}
    splits: dict[str, tuple[str, str, float, str, str]] = {}
    leaves: dict[str, tuple[int, ...]] = {}

    def walk(node: PureBallNode) -> None:
        if node.path in EXPECTED_BALL_CENTRES:
            centres[node.path] = (node.centroid, node.radius)
        if node.left is None and node.right is None:
            leaves[node.path] = node.indices
            return
        assert node.left is not None and node.right is not None
        assert node.pivot is not None and node.far is not None
        assert node.threshold is not None
        left_names = "".join(NAMES[index] for index in node.left.indices)
        right_names = "".join(NAMES[index] for index in node.right.indices)
        splits[node.path] = (
            NAMES[node.pivot],
            NAMES[node.far],
            node.threshold,
            left_names,
            right_names,
        )
        walk(node.left)
        walk(node.right)

    walk(root)
    return centres, splits, leaves


def search_ball(
    root: PureBallNode,
) -> tuple[
    int,
    float,
    tuple[str, ...],
    tuple[tuple[str, float], ...],
]:
    best_distance = float("inf")
    best_index: int | None = None
    visited: list[str] = []
    pruned: list[tuple[str, float]] = []

    def gap(node: PureBallNode) -> float:
        return euclidean(QUERY, node.centroid) - node.radius

    def search(node: PureBallNode) -> None:
        nonlocal best_distance, best_index
        visited.append(node.path)
        if node.left is None and node.right is None:
            for index in node.indices:
                distance = euclidean(QUERY, POINTS[index])
                if distance < best_distance:
                    best_distance = distance
                    best_index = index
            return
        assert node.left is not None and node.right is not None
        near, far = (
            (node.left, node.right)
            if gap(node.left) <= gap(node.right)
            else (node.right, node.left)
        )
        search(near)
        far_gap = gap(far)
        if far_gap >= best_distance:
            pruned.append((far.path, far_gap))
        else:
            search(far)

    search(root)
    assert best_index is not None
    return best_index, best_distance, tuple(visited), tuple(pruned)


def _check_pure_python() -> None:
    kd_root = build_kd(tuple(range(len(POINTS))))
    kd_splits, kd_leaves = inspect_kd(kd_root)
    assert kd_splits == EXPECTED_KD_SPLITS
    assert kd_leaves == EXPECTED_KD_LEAVES
    kd_index, kd_distance, kd_visited, kd_decisions = search_kd(kd_root)
    assert kd_index == 1 and isclose(kd_distance, 1.0, rel_tol=0.0, abs_tol=ATOL)
    assert len(kd_visited) == 5
    assert tuple(action for _, _, action in kd_decisions) == (
        "EXPLORE",
        "PRUNE",
        "PRUNE",
    )
    assert tuple(round(value, 6) for _, value, _ in kd_decisions) == (
        0.0,
        3.0,
        1.0,
    )

    ball_root = build_ball(tuple(range(len(POINTS))))
    centres, ball_splits, ball_leaves = inspect_ball(ball_root)
    assert ball_leaves == EXPECTED_BALL_LEAVES
    assert ball_splits == EXPECTED_BALL_SPLITS
    for path, expected_centre in EXPECTED_BALL_CENTRES.items():
        actual_centre, actual_radius = centres[path]
        assert all(
            isclose(actual, expected, rel_tol=0.0, abs_tol=ATOL)
            for actual, expected in zip(actual_centre, expected_centre, strict=True)
        )
        assert isclose(
            actual_radius,
            EXPECTED_BALL_RADII[path],
            rel_tol=0.0,
            abs_tol=ATOL,
        )
    ball_index, ball_distance, ball_visited, ball_pruned = search_ball(ball_root)
    assert ball_index == 1 and isclose(ball_distance, 1.0, rel_tol=0.0, abs_tol=ATOL)
    assert len(ball_visited) == 7
    assert tuple(path for path, _ in ball_pruned) == (
        "root.R.L.R",
        "root.R.R",
        "root.L.L.L",
        "root.L.R",
    )
    assert tuple(round(gap_value, 6) for _, gap_value in ball_pruned) == (
        4.123106,
        3.594056,
        3.605551,
        1.954395,
    )

    brute = [(euclidean(QUERY, point), index) for index, point in enumerate(POINTS)]
    brute_index = min(brute)[1]
    assert brute_index == kd_index == ball_index == 1
    print("PASS: independent pure-Python construction, searches, and brute force.")


def _check_scikit_learn() -> None:
    import numpy as np
    import sklearn
    from sklearn.neighbors import BallTree, KDTree, KNeighborsClassifier

    if sklearn.__version__ != "1.5.1":
        raise RuntimeError(
            "The frozen cross-check targets scikit-learn 1.5.1; "
            f"found {sklearn.__version__}"
        )

    X = np.asarray(POINTS, dtype=np.float64)
    y = np.asarray(LABELS, dtype=np.float64)
    query = np.asarray(QUERY, dtype=np.float64).reshape(1, -1)

    for tree_type in (KDTree, BallTree):
        tree = tree_type(X, leaf_size=1)
        distances, indices = tree.query(query, k=1)
        assert int(indices[0, 0]) == 1
        assert isclose(float(distances[0, 0]), 1.0, rel_tol=0.0, abs_tol=ATOL)

    for algorithm in ("brute", "kd_tree", "ball_tree"):
        classifier = KNeighborsClassifier(
            n_neighbors=1,
            algorithm=algorithm,
            leaf_size=1,
        )
        classifier.fit(X, y)
        assert int(classifier.predict(query)[0]) == 0

    print("PASS: scikit-learn 1.5.1 KDTree, BallTree, and classifier result checks.")


def main() -> None:
    _check_pure_python()
    _check_scikit_learn()


if __name__ == "__main__":
    main()
