"""Tests for src.train_model — run with: python -m unittest discover -s tests -v

Standard library + numpy only. The model is plain logistic regression, so
its maths (sigmoid, AUC, confusion matrix) are pinned with small examples.
"""

from __future__ import annotations

import unittest

import numpy as np

from src.train_model import (confusion, fit_logistic, predict_proba,
                             roc_auc)


class TestRocAuc(unittest.TestCase):
    def test_perfect_ranking_is_one(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(roc_auc(y, scores), 1.0)

    def test_worst_ranking_is_zero(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        self.assertAlmostEqual(roc_auc(y, scores), 0.0)

    def test_random_ranking_is_half(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(roc_auc(y, scores), 0.5)

    def test_ties_are_averaged(self):
        y = np.array([0, 1])
        scores = np.array([0.7, 0.7])
        self.assertAlmostEqual(roc_auc(y, scores), 0.5)


class TestConfusion(unittest.TestCase):
    def test_counts(self):
        y_true = np.array([1, 1, 0, 0, 1, 0])
        y_pred = np.array([1, 0, 1, 0, 1, 0])
        cm = confusion(y_true, y_pred)
        self.assertEqual(cm, {"tp": 2, "fp": 1, "fn": 1, "tn": 2})


class TestFitLogistic(unittest.TestCase):
    def test_learns_separable_signal(self):
        rng = np.random.default_rng(0)
        n = 200
        x = rng.normal(0, 1, size=(n, 1))
        y = (x[:, 0] > 0).astype(float)
        w, b = fit_logistic(x, y, lr=0.5, epochs=500)
        proba = predict_proba(x, w, b)
        pred = (proba >= 0.5).astype(int)
        accuracy = (pred == y).mean()
        self.assertGreater(accuracy, 0.95)
        self.assertGreater(roc_auc(y, proba), 0.95)

    def test_coefficient_sign_matches_signal(self):
        rng = np.random.default_rng(1)
        n = 300
        x = rng.normal(0, 1, size=(n, 2))
        # Only feature 0 drives the label; feature 1 is noise.
        y = (x[:, 0] + rng.normal(0, 0.5, size=n) > 0).astype(float)
        w, _ = fit_logistic(x, y, lr=0.5, epochs=600)
        self.assertGreater(w[0], 0.5)
        self.assertLess(abs(w[1]), abs(w[0]))

    def test_probabilities_in_range(self):
        rng = np.random.default_rng(2)
        x = rng.normal(0, 1, size=(50, 3))
        y = rng.integers(0, 2, size=50).astype(float)
        w, b = fit_logistic(x, y, lr=0.5, epochs=200)
        proba = predict_proba(x, w, b)
        self.assertTrue(((proba >= 0) & (proba <= 1)).all())


if __name__ == "__main__":
    unittest.main()
