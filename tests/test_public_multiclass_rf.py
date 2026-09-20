import random
import unittest
from src.mnist_utils import preprocess_mnist
from src.random_forest import RandomForestClassifier


class TestPublicRFMultiClass(unittest.TestCase):

    def setUp(self):
        random.seed(42)
        self.X_train, self.y_train = preprocess_mnist(
            "data/multiclass_train.csv", is_train=True
        )

    def test_multiclass_prediction_shape_and_range(self):
        """Verify Random Forest predicts class labels within valid MNIST digit range [0-9]."""
        rf = RandomForestClassifier(n_estimators=3, max_depth=4)
        rf.fit(self.X_train[:50], self.y_train[:50])

        preds = rf.predict(self.X_train[:15])

        self.assertEqual(len(preds), 15)
        # Check that predictions fall in the 10 digit classes
        self.assertTrue(all(0 <= p <= 9 for p in preds))

    def test_overfitting_small_subset(self):
        """Random Forest should easily fit a tiny subset across multiple classes."""
        rf = RandomForestClassifier(n_estimators=10, max_depth=8)
        X_sub, y_sub = self.X_train[:30], self.y_train[:30]

        rf.fit(X_sub, y_sub)
        preds = rf.predict(X_sub)

        accuracy = sum(p == y for p, y in zip(preds, y_sub)) / len(y_sub)
        self.assertGreaterEqual(accuracy, 0.80)

    def test_single_sample_fit(self):
        """Verify model handles fitting on a single multi-class data sample."""
        rf = RandomForestClassifier(n_estimators=2, max_depth=3)
        X_single = [self.X_train[0]]
        y_single = [self.y_train[0]]

        rf.fit(X_single, y_single)
        preds = rf.predict(X_single)

        self.assertEqual(preds, y_single)

    def test_single_tree_multiclass(self):
        """Verify a single decision tree (n_estimators=1) handles multi-class prediction."""
        rf = RandomForestClassifier(n_estimators=1, max_depth=4)
        rf.fit(self.X_train[:40], self.y_train[:40])
        preds = rf.predict(self.X_train[:10])

        self.assertEqual(len(rf.trees), 1)
        self.assertEqual(len(preds), 10)
        self.assertTrue(all(0 <= p <= 9 for p in preds))

    def test_custom_max_features(self):
        """Ensure custom max_features parameter functions correctly on multi-class feature vectors."""
        rf = RandomForestClassifier(n_estimators=3, max_depth=3, max_features=10)
        rf.fit(self.X_train[:30], self.y_train[:30])

        self.assertEqual(len(rf.trees), 3)
        for tree in rf.trees:
            self.assertEqual(tree.max_features, 10)


if __name__ == "__main__":
    unittest.main()