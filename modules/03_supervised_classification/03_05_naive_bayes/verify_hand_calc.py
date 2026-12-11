"""Deterministic W3 verification for 03.05 Gaussian Naive Bayes."""

from __future__ import annotations

import math

import numpy as np

from w3_implementation import (
    fit_gaussian_nb,
    gaussian_log_joint,
    gaussian_predict,
    gaussian_predict_proba,
)


RTOL = 1e-12
ATOL = 1e-12

X = np.array(
    [
        [0.0, 0.0],
        [2.0, 0.0],
        [0.0, 2.0],
        [2.0, 2.0],
        [4.0, 4.0],
        [6.0, 4.0],
        [4.0, 6.0],
        [6.0, 6.0],
    ],
    dtype=np.float64,
)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
clear_query = np.array([3.0, 2.0], dtype=np.float64)
tie_query = np.array([3.0, 3.0], dtype=np.float64)


def independent_parameters():
    classes = [0, 1]
    means = []
    variances = []
    priors = []
    for class_label in classes:
        rows = [X[i] for i in range(len(y)) if y[i] == class_label]
        mean = [
            sum(row[j] for row in rows) / len(rows)
            for j in range(X.shape[1])
        ]
        variance = [
            sum((row[j] - mean[j]) ** 2 for row in rows) / len(rows)
            for j in range(X.shape[1])
        ]
        means.append(mean)
        variances.append(variance)
        priors.append(len(rows) / len(y))
    return np.asarray(priors), np.asarray(means), np.asarray(variances)


def independent_log_joint(priors, means, variances, query):
    output = []
    for c in range(2):
        terms = []
        for j in range(2):
            terms.append(
                -0.5 * math.log(2.0 * math.pi * variances[c, j])
                - ((query[j] - means[c, j]) ** 2)
                / (2.0 * variances[c, j])
            )
        output.append(math.log(priors[c]) + sum(terms))
    return np.asarray(output, dtype=np.float64)


def main() -> None:
    model = fit_gaussian_nb(X, y)

    np.testing.assert_array_equal(model.classes, np.array([0, 1]))
    np.testing.assert_allclose(
        model.class_prior,
        np.array([0.5, 0.5]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        model.means,
        np.array([[1.0, 1.0], [5.0, 5.0]]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        model.variances,
        np.array([[1.0, 1.0], [1.0, 1.0]]),
        rtol=RTOL,
        atol=ATOL,
    )

    priors, means, variances = independent_parameters()
    np.testing.assert_allclose(priors, model.class_prior, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(means, model.means, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(variances, model.variances, rtol=RTOL, atol=ATOL)

    clear_log_joints = gaussian_log_joint(model, clear_query)
    expected_clear_logs = np.array(
        [[-5.031024246969291, -9.031024246969291]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        clear_log_joints,
        expected_clear_logs,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        independent_log_joint(priors, means, variances, clear_query),
        clear_log_joints[0],
        rtol=RTOL,
        atol=ATOL,
    )

    clear_proba = gaussian_predict_proba(model, clear_query)
    np.testing.assert_allclose(
        clear_proba,
        np.array([[0.9820137900379085, 0.01798620996209158]]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        clear_proba.sum(axis=1),
        np.ones(1),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(
        gaussian_predict(model, clear_query),
        np.array([0], dtype=np.int64),
    )

    tie_log_joints = gaussian_log_joint(model, tie_query)
    np.testing.assert_allclose(
        tie_log_joints,
        np.array([[-6.531024246969291, -6.531024246969291]]),
        rtol=RTOL,
        atol=ATOL,
    )
    tie_proba = gaussian_predict_proba(model, tie_query)
    np.testing.assert_allclose(
        tie_proba,
        np.array([[0.5, 0.5]]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(
        gaussian_predict(model, tie_query),
        np.array([0], dtype=np.int64),
    )

    batch_queries = np.vstack([clear_query, tie_query])
    batch_proba = gaussian_predict_proba(model, batch_queries)
    np.testing.assert_allclose(
        batch_proba,
        np.array(
            [
                [0.9820137900379085, 0.01798620996209158],
                [0.5, 0.5],
            ]
        ),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        batch_proba.sum(axis=1),
        np.ones(2),
        rtol=RTOL,
        atol=ATOL,
    )

    # Scikit-learn API cross-check uses the frozen no-smoothing Gaussian model.
    try:
        from sklearn.naive_bayes import GaussianNB

        sklearn_model = GaussianNB(priors=None, var_smoothing=0.0).fit(X, y)
        np.testing.assert_allclose(
            sklearn_model.class_prior_,
            model.class_prior,
            rtol=RTOL,
            atol=ATOL,
        )
        np.testing.assert_allclose(
            sklearn_model.theta_,
            model.means,
            rtol=RTOL,
            atol=ATOL,
        )
        np.testing.assert_allclose(
            sklearn_model.var_,
            model.variances,
            rtol=RTOL,
            atol=ATOL,
        )
        np.testing.assert_allclose(
            sklearn_model.predict_proba(batch_queries),
            batch_proba,
            rtol=RTOL,
            atol=ATOL,
        )
        np.testing.assert_array_equal(
            sklearn_model.predict(batch_queries),
            gaussian_predict(model, batch_queries),
        )
        sklearn_status = "available"
    except ImportError:
        sklearn_status = "not installed"

    _assert_raises(ValueError, lambda: fit_gaussian_nb(np.empty((0, 2)), np.array([], dtype=np.int64)))
    _assert_raises(ValueError, lambda: fit_gaussian_nb(X, y[:-1]))
    _assert_raises(TypeError, lambda: fit_gaussian_nb(X, np.array([0.0] * 8)))
    _assert_raises(ValueError, lambda: fit_gaussian_nb(X, np.array([0] * 8)))
    _assert_raises(
        ValueError,
        lambda: fit_gaussian_nb(
            np.ones((8, 1), dtype=np.float64),
            y,
        ),
    )
    _assert_raises(ValueError, lambda: gaussian_predict(model, np.array([np.nan, 1.0])))
    _assert_raises(ValueError, lambda: gaussian_predict(model, np.array([[1.0, 2.0, 3.0]])))

    print("PASS: frozen Gaussian means, variances, priors, posteriors, ties.")
    print("available NumPy:", np.__version__)
    print("scikit-learn runtime:", sklearn_status)


def _assert_raises(exception_type, function):
    try:
        function()
    except exception_type:
        return
    raise AssertionError(f"Expected {exception_type.__name__}")


if __name__ == "__main__":
    main()
