# 🧠 ML Deconstructed

> Machine learning taught as a chain you can inspect: intuition → visible data → derivation → hand calculation → executable code.

[![CI](https://github.com/MAqeel151214/ML-Deconstructed/actions/workflows/ci.yml/badge.svg)](https://github.com/MAqeel151214/ML-Deconstructed/actions/workflows/ci.yml)

📖 **Read online:** <https://MAqeel151214.github.io/ML-Deconstructed/>

## What makes this different

Each published lesson uses a small, fully visible example to connect the mathematics to code. The core teaching standard is:

1. explain the problem in plain language;
2. define notation before using it;
3. derive the important formulae step by step;
4. work through a complete hand calculation;
5. implement the idea in clear NumPy code;
6. verify deterministic teaching calculations with executable assertions; and
7. show pitfalls, exercises, references, and a useful visual explanation.

Where a meaningful equivalent exists, lessons also compare the teaching implementation with an established library. Animations are used when motion is essential to the concept; a clear static visual is used otherwise.

## Who this is for

Start with Module 00 if you know basic Python but want to build the mathematical intuition behind machine learning. You should be comfortable with variables, lists, functions, and elementary arithmetic. Each lesson states its specific prerequisites and learning outcomes.

## Curriculum

| Module | Lessons |
|---|---:|
| 00 — Math Foundations | 8 |
| 01 — ML Fundamentals | 6 |
| 02 — Supervised Regression | 8 |
| 03 — Supervised Classification | 10 |
| 04 — Ensemble Methods | 8 |
| 05 — Unsupervised Learning | 8 |
| 06 — Neural Networks & Deep Learning | 10 |
| 07 — Model Evaluation & Selection | 7 |
| 08 — Feature Engineering & Preprocessing | 7 |
| 09 — Capstones & Case Studies | 5 |

Published lessons appear in the online table of contents as they pass the project’s verification and review checks.

### Published lessons

- **Module 00 — Math Foundations:** [00.01 — Vectors & Dot Products: The Engine of Predictions](modules/00_math_foundations/00_01_vectors_dot_products/notebook.ipynb)
- **Module 00 — Math Foundations:** [00.02 — Matrix Operations & Transformations](modules/00_math_foundations/00_02_matrix_operations_transformations/notebook.ipynb)
- **Module 00 — Math Foundations:** [00.03 — Eigenvectors & Eigenvalues](modules/00_math_foundations/00_03_eigenvectors_eigenvalues/notebook.ipynb)
- **Module 00 — Math Foundations:** [00.04 — Derivatives & Gradients](modules/00_math_foundations/00_04_derivatives_gradients/notebook.ipynb)
- **Module 00 — Math Foundations:** [00.05 — Partial Derivatives & the Chain Rule](modules/00_math_foundations/00_05_partial_derivatives_chain_rule/notebook.ipynb)
- **Module 00 — Math Foundations:** [00.06 — Probability Distributions for Machine Learning](modules/00_math_foundations/00_06_probability_distributions/notebook.ipynb)
- **Module 00 — Math Foundations:** [00.07 — Bayes' Theorem: Updating Beliefs with Evidence](modules/00_math_foundations/00_07_bayes_theorem/notebook.ipynb)
- **Module 00 — Math Foundations:** [00.08 — NumPy Vectorization: Batched Linear Prediction](modules/00_math_foundations/00_08_numpy_vectorization/notebook.ipynb)
- **Module 01 — ML Fundamentals:** [01.01 — The Learning Paradigm](modules/01_ml_fundamentals/01_01_learning_paradigm/notebook.ipynb)
- **Module 01 — ML Fundamentals:** [01.02 — Loss Functions Deconstructed](modules/01_ml_fundamentals/01_02_loss_functions_deconstructed/notebook.ipynb)
- **Module 01 — ML Fundamentals:** [01.03 — The Bias-Variance Tradeoff](modules/01_ml_fundamentals/01_03_bias_variance_tradeoff/notebook.ipynb)
- **Module 01 — ML Fundamentals:** [01.04 — Train, Validate, Test](modules/01_ml_fundamentals/01_04_train_validate_test/notebook.ipynb)
- **Module 01 — ML Fundamentals:** [01.05 — Gradient Descent: Taking Steps Down a Loss Landscape](modules/01_ml_fundamentals/01_05_gradient_descent/notebook.ipynb)
- **Module 01 — ML Fundamentals:** [01.06 — Estimator APIs: Fit, Predict, Inspect](modules/01_ml_fundamentals/01_06_estimator_apis/notebook.ipynb)
- **Module 02 — Supervised Regression:** [02.01 — Simple Linear Regression: OLS](modules/02_supervised_regression/02_01_simple_linear_regression_ols/notebook.ipynb)
- **Module 02 — Supervised Regression:** [02.02 — Multiple Linear Regression: From Features to Coefficients](modules/02_supervised_regression/02_02_multiple_linear_regression/notebook.ipynb)
- **Module 02 — Supervised Regression:** [02.03 — Gradient Descent for Regression](modules/02_supervised_regression/02_03_gradient_descent_regression/notebook.ipynb)
- **Module 02 — Supervised Regression:** [02.04 — Polynomial Regression](modules/02_supervised_regression/02_04_polynomial_regression/notebook.ipynb)
- **Module 02 — Supervised Regression:** [02.05 — Ridge Regression](modules/02_supervised_regression/02_05_ridge_regression/notebook.ipynb)
- **Module 02 — Supervised Regression:** [02.06 — Lasso Regression (L1)](modules/02_supervised_regression/02_06_lasso_regression/notebook.ipynb)
- **Module 02 — Supervised Regression:** [02.07 — Elastic Net](modules/02_supervised_regression/02_07_elastic_net/notebook.ipynb)
- **Module 02 — Supervised Regression:** [02.08 — Decision Tree Regression](modules/02_supervised_regression/02_08_decision_tree_regression/notebook.ipynb)
- **Module 03 — Supervised Classification:** [03.01 — Logistic Regression: From Features to Probabilities](modules/03_supervised_classification/03_01_logistic_regression_from_features_to_probabilities/notebook.ipynb)
- **Module 03 — Supervised Classification:** [03.02 — Cross-Entropy & GD for Classification](modules/03_supervised_classification/03_02_cross_entropy_gd_classification/notebook.ipynb)
- **Module 03 — Supervised Classification:** [03.03 — KNN: Distance Metrics](modules/03_supervised_classification/03_03_knn_distance_metrics/notebook.ipynb)
- **Module 03 — Supervised Classification:** [03.04 — KD-Trees & Ball Trees](modules/03_supervised_classification/03_04_kd_trees_ball_trees/notebook.ipynb)
- **Module 03 — Supervised Classification:** [03.05 — Naive Bayes](modules/03_supervised_classification/03_05_naive_bayes/notebook.ipynb)
- **Module 03 — Supervised Classification:** [03.06 — Decision Trees: Gini & Information Gain](modules/03_supervised_classification/03_06_decision_trees_gini_information_gain/notebook.ipynb)

## Run a lesson locally

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Run a lesson notebook in Jupyter, or use any browser-launch link included in that lesson. Browser launch links are provided only for platforms that are actively maintained for the lesson.

## Contributing

Developers, engineers, educators, and learners are welcome to improve the curriculum with lessons, corrections, explanations, visuals, accessibility improvements, suggestions, and new ideas. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, lesson standard, verification commands, and pull request guidance.

## License

This repository is released under the [MIT License](LICENSE).
