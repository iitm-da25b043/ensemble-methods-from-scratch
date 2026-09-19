import unittest
import os
from src.decision_tree import DecisionTreeClassifier
from src.data_loader import load_titanic_data

class TestPruningPublic(unittest.TestCase):

    def setUp(self):
        self.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        self.train_path = os.path.join(self.data_dir, 'titanic_train.csv')

    def test_pruning_reduces_or_maintains_size(self):
        """Ensure post-pruning results in a tree size <= unpruned tree size."""
        if not os.path.exists(self.train_path):
            self.skipTest("titanic_train.csv not found in data/")

        X, y, _ = load_titanic_data(self.train_path)
        
        # Train/validation split (80/20)
        split_idx = int(0.8 * len(X))
        X_train, y_train = X[:split_idx], y[:split_idx]
        X_val, y_val = X[split_idx:], y[split_idx:]

        # Train overfitted tree (large max_depth)
        clf = DecisionTreeClassifier(max_depth=10, min_samples_split=2)
        clf.fit(X_train, y_train)

        initial_node_count = clf.get_node_count()
        clf.prune(X_val, y_val)
        pruned_node_count = clf.get_node_count()

        self.assertLessEqual(pruned_node_count, initial_node_count)

if __name__ == '__main__':
    unittest.main()