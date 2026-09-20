import random
import unittest
from src.data_utils import preprocess_titanic
from src.random_forest import RandomForestClassifier

import random
import unittest
from src.data_utils import preprocess_titanic
from src.random_forest import DecisionTree, RandomForestClassifier


class TestPublicRandomForest(unittest.TestCase):

    def setUp(self):
        random.seed(42)
        self.train_path = "data/titanic_train.csv"
        self.X_train, self.y_train = preprocess_titanic(
            self.train_path, is_train=True
        )

    def test_fit_and_predict_shape(self):
        """Ensure model trains and outputs predictions of the correct dimensions."""
        rf = RandomForestClassifier(n_estimators=3, max_depth=3)
        rf.fit(self.X_train[:50], self.y_train[:50])
        preds = rf.predict(self.X_train[:10])

        self.assertEqual(len(preds), 10)
        self.assertTrue(all(p in [0, 1] for p in preds))

    def test_overfitting_capability(self):
        """A deep ensemble should perform well on a small subset."""
        rf = RandomForestClassifier(n_estimators=10, max_depth=10)
        X_sub, y_sub = self.X_train[:30], self.y_train[:30]
        rf.fit(X_sub, y_sub)
        preds = rf.predict(X_sub)

        accuracy = sum(p == y for p, y in zip(preds, y_sub)) / len(y_sub)
        self.assertGreaterEqual(accuracy, 0.85)

    def test_single_tree_forest(self):
        """Verify forest with n_estimators=1 functions properly."""
        rf = RandomForestClassifier(n_estimators=1, max_depth=3)
        rf.fit(self.X_train[:40], self.y_train[:40])
        preds = rf.predict(self.X_train[:10])

        self.assertEqual(len(rf.trees), 1)
        self.assertEqual(len(preds), 10)

    def test_single_sample_fit(self):
        """Model should fit gracefully on a single training example."""
        rf = RandomForestClassifier(n_estimators=2, max_depth=2)
        X_single = [self.X_train[0]]
        y_single = [self.y_train[0]]

        rf.fit(X_single, y_single)
        preds = rf.predict(X_single)

        self.assertEqual(preds, y_single)

    def test_max_features_parameter(self):
        """Verify custom max_features settings are respected during tree building."""
        rf = RandomForestClassifier(n_estimators=3, max_depth=2, max_features=2)
        rf.fit(self.X_train[:30], self.y_train[:30])

        self.assertEqual(len(rf.trees), 3)
        for tree in rf.trees:
            self.assertEqual(tree.max_features, 2)


if __name__ == "__main__":
    unittest.main()