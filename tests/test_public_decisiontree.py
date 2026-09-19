import unittest
import os
from src.decision_tree import DecisionTreeClassifier
from src.data_loader import load_titanic_data

class TestDecisionTreePublic(unittest.TestCase):

    def setUp(self):
        self.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        self.train_path = os.path.join(self.data_dir, 'titanic_train.csv')

    def test_gini_impurity_calculation(self):
        """Test pure vs mixed impurity calculations."""
        pure_labels = [1, 1, 1, 1]
        mixed_labels = [1, 1, 0, 0]
        self.assertAlmostEqual(DecisionTreeClassifier.gini_impurity(pure_labels), 0.0)
        self.assertAlmostEqual(DecisionTreeClassifier.gini_impurity(mixed_labels), 0.5)

    def test_entropy_calculation(self):
        """Test entropy calculations for pure vs equal splits."""
        pure_labels = [0, 0, 0]
        mixed_labels = [1, 0]
        self.assertAlmostEqual(DecisionTreeClassifier.entropy(pure_labels), 0.0)
        self.assertAlmostEqual(DecisionTreeClassifier.entropy(mixed_labels), 1.0)

    def test_fit_and_predict_titanic_data(self):
        """Basic integration test loading real data and predicting."""
        if not os.path.exists(self.train_path):
            self.skipTest("titanic_train.csv not found in data/")

        X, y, _ = load_titanic_data(self.train_path)
        clf = DecisionTreeClassifier(criterion='gini', max_depth=3)
        clf.fit(X, y)
        predictions = clf.predict(X)

        self.assertEqual(len(predictions), len(y))
        # Basic accuracy check (depth=3 should comfortably achieve > 70% accuracy)
        correct = sum(1 for p, actual in zip(predictions, y) if p == actual)
        accuracy = correct / len(y)
        self.assertGreater(accuracy, 0.70)

if __name__ == '__main__':
    unittest.main()