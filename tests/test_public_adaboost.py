import unittest
from src.adaboost import AdaBoostClassifier
from src.data_utils import preprocess_titanic


class TestPublicAdaBoost(unittest.TestCase):

    def setUp(self):
        self.train_path = "data/titanic_train.csv"
        self.X_train, self.y_train = preprocess_titanic(
            self.train_path, is_train=True
        )

    def test_fit_and_predict_shape(self):
        """Ensure AdaBoost trains and outputs expected shapes and binary values."""
        model = AdaBoostClassifier(n_estimators=5)
        model.fit(self.X_train[:50], self.y_train[:50])
        preds = model.predict(self.X_train[:10])

        self.assertEqual(len(preds), 10)
        self.assertTrue(all(p in [0, 1] for p in preds))

    def test_stump_creation_count(self):
        """Verify that AdaBoost generates the requested number of weak learners."""
        n_stumps = 7
        model = AdaBoostClassifier(n_estimators=n_stumps)
        model.fit(self.X_train[:30], self.y_train[:30])

        self.assertEqual(len(model.estimators), n_stumps)

    def test_training_accuracy_improvement(self):
        """Boosting should fit a small toy dataset accurately."""
        model = AdaBoostClassifier(n_estimators=15)
        X_sub, y_sub = self.X_train[:40], self.y_train[:40]
        model.fit(X_sub, y_sub)
        preds = model.predict(X_sub)

        accuracy = sum(p == y for p, y in zip(preds, y_sub)) / len(y_sub)
        self.assertGreaterEqual(accuracy, 0.75)

    def test_single_stump_adaboost(self):
        """Verify model works properly when n_estimators=1."""
        model = AdaBoostClassifier(n_estimators=1)
        model.fit(self.X_train[:40], self.y_train[:40])
        preds = model.predict(self.X_train[:10])

        self.assertEqual(len(model.estimators), 1)
        self.assertEqual(len(preds), 10)
        self.assertTrue(all(p in [0, 1] for p in preds))

    def test_single_sample_fit(self):
        """AdaBoost should handle fitting on a single training row."""
        model = AdaBoostClassifier(n_estimators=3)
        X_single = [self.X_train[0]]
        y_single = [self.y_train[0]]

        model.fit(X_single, y_single)
        preds = model.predict(X_single)

        self.assertEqual(preds, y_single)


if __name__ == "__main__":
    unittest.main()