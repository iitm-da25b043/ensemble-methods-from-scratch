import unittest
from src.multiclass_metrics import categorical_cross_entropy, top_k_accuracy


class TestPublicMetrics(unittest.TestCase):

    def test_categorical_cross_entropy_perfect_predictions(self):
        """Cross entropy should be close to 0 for near-perfect predictions."""
        y_true = [0, 1, 2]
        y_pred = [
            [0.99, 0.005, 0.005],
            [0.005, 0.99, 0.005],
            [0.005, 0.005, 0.99],
        ]
        loss = categorical_cross_entropy(y_true, y_pred)
        self.assertAlmostEqual(loss, 0.01, places=1)

    def test_top_k_accuracy_basic(self):
        """Test top-1 and top-2 accuracy calculation."""
        y_true = [0, 2]
        # Sample 0: true is 0, highest prob is index 1 -> top-1 miss, top-2 hit
        # Sample 1: true is 2, highest prob is index 2 -> top-1 hit, top-2 hit
        y_pred = [
            [0.4, 0.5, 0.1],
            [0.1, 0.1, 0.8],
        ]

        top1_acc = top_k_accuracy(y_true, y_pred, k=1)
        top2_acc = top_k_accuracy(y_true, y_pred, k=2)

        self.assertEqual(top1_acc, 0.5)
        self.assertEqual(top2_acc, 1.0)

    def test_empty_inputs(self):
        """Metrics should return 0.0 gracefully when passed empty lists."""
        self.assertEqual(categorical_cross_entropy([], []), 0.0)
        self.assertEqual(top_k_accuracy([], [], k=1), 0.0)

    def test_top_k_greater_than_num_classes(self):
        """Top-k accuracy should be 1.0 when k equals or exceeds total class count."""
        y_true = [0, 1]
        y_pred = [[0.2, 0.8], [0.9, 0.1]]  # Completely incorrect top-1 predictions

        # Asking for top-2 on a 2-class problem guarantees a hit
        top2_acc = top_k_accuracy(y_true, y_pred, k=2)
        top5_acc = top_k_accuracy(y_true, y_pred, k=5)

        self.assertEqual(top2_acc, 1.0)
        self.assertEqual(top5_acc, 1.0)


if __name__ == "__main__":
    unittest.main()