"""Independent W4 verification for 03.05 Gaussian Naive Bayes.

The pure-Python pathway does not import the W3 implementation.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.naive_bayes import GaussianNB


X = [
    (0.0, 0.0),
    (2.0, 0.0),
    (0.0, 2.0),
    (2.0, 2.0),
    (4.0, 4.0),
    (6.0, 4.0),
    (4.0, 6.0),
    (6.0, 6.0),
]
Y = [0, 0, 0, 0, 1, 1, 1, 1]
CLEAR_QUERY = (3.0, 2.0)
TIE_QUERY = (3.0, 3.0)
RTOL = 1e-12
ATOL = 1e-12


def pure_fit():
    priors = []
    means = []
    variances = []
    for label in (0, 1):
        rows = [row for row, target in zip(X, Y, strict=True) if target == label]
        priors.append(len(rows) / len(X))
        mean = tuple(
            sum(row[j] for row in rows) / len(rows)
            for j in range(2)
        )
        variance = tuple(
            sum((row[j] - mean[j]) ** 2 for row in rows) / len(rows)
            for j in range(2)
        )
        means.append(mean)
        variances.append(variance)
    return tuple(priors), tuple(means), tuple(variances)


def gaussian_density(query_j, mean, variance):
    return (
        1.0 / math.sqrt(2.0 * math.pi * variance)
        * math.exp(-((query_j - mean) ** 2) / (2.0 * variance))
    )


def pure_scores(query):
    priors, means, variances = pure_fit()
    log_joints = []
    posteriors_raw = []
    for label in (0, 1):
        likelihood = 1.0
        log_likelihood = 0.0
        for j in range(2):
            density = gaussian_density(
                query[j],
                means[label][j],
                variances[label][j],
            )
            likelihood *= density
            log_likelihood += math.log(density)
        joint = priors[label] * likelihood
        posteriors_raw.append(joint)
        log_joints.append(math.log(priors[label]) + log_likelihood)
    evidence = sum(posteriors_raw)
    posterior = tuple(value / evidence for value in posteriors_raw)
    return priors, means, variances, log_joints, posterior


def pure_check():
    priors, means, variances = pure_fit()
    assert math.isclose(priors[0], 0.5, rel_tol=0.0, abs_tol=ATOL)
    assert math.isclose(priors[1], 0.5, rel_tol=0.0, abs_tol=ATOL)
    assert means == ((1.0, 1.0), (5.0, 5.0))
    assert variances == ((1.0, 1.0), (1.0, 1.0))

    clear_logs = pure_scores(CLEAR_QUERY)[3]
    clear_posterior = pure_scores(CLEAR_QUERY)[4]
    assert math.isclose(clear_logs[0], -5.031024246969291, rel_tol=0.0, abs_tol=ATOL)
    assert math.isclose(clear_logs[1], -9.031024246969291, rel_tol=0.0, abs_tol=ATOL)
    assert math.isclose(clear_posterior[0], 0.9820137900379085, rel_tol=0.0, abs_tol=ATOL)
    assert math.isclose(clear_posterior[1], 0.01798620996209158, rel_tol=0.0, abs_tol=ATOL)
    assert clear_posterior[0] > clear_posterior[1]

    tie_logs = pure_scores(TIE_QUERY)[3]
    tie_posterior = pure_scores(TIE_QUERY)[4]
    assert math.isclose(tie_logs[0], -6.531024246969291, rel_tol=0.0, abs_tol=ATOL)
    assert math.isclose(tie_logs[1], -6.531024246969291, rel_tol=0.0, abs_tol=ATOL)
    assert math.isclose(tie_posterior[0], 0.5, rel_tol=0.0, abs_tol=ATOL)
    assert math.isclose(tie_posterior[1], 0.5, rel_tol=0.0, abs_tol=ATOL)

    print("PASS: independent pure-Python Gaussian parameters and posteriors.")


def sklearn_check():
    import sklearn

    if sklearn.__version__ != "1.5.1":
        raise RuntimeError(
            "The frozen cross-check targets scikit-learn 1.5.1; "
            f"found {sklearn.__version__}"
        )

    X_array = np.asarray(X, dtype=np.float64)
    y_array = np.asarray(Y, dtype=np.int64)
    queries = np.asarray([CLEAR_QUERY, TIE_QUERY], dtype=np.float64)

    model = GaussianNB(priors=None, var_smoothing=0.0).fit(X_array, y_array)
    np.testing.assert_allclose(
        model.class_prior_,
        np.array([0.5, 0.5]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        model.theta_,
        np.array([[1.0, 1.0], [5.0, 5.0]]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        model.var_,
        np.array([[1.0, 1.0], [1.0, 1.0]]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        model.predict_proba(queries),
        np.array(
            [
                [0.9820137900379085, 0.01798620996209158],
                [0.5, 0.5],
            ]
        ),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(model.predict(queries), np.array([0, 0]))

    print("PASS: scikit-learn 1.5.1 GaussianNB parameters, posteriors, and ties.")


def main():
    pure_check()
    sklearn_check()


if __name__ == "__main__":
    main()
