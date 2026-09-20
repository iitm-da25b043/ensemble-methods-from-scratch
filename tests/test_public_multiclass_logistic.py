import unittest
from src.mnist_utils import preprocess_mnist
from src.multiclass_logistic import MultiClassLogisticRegression


class TestPublicMultiClassLogistic(unittest.TestCase):

    def setUp(self):
        self.train_path = "data/multiclass_train.csv"
        self.X_train, self.y_train = preprocess_mnist(
            self.train_path, is_train=True
        )

    def test_fit_and_predict_shape(self):
        """Verify model returns predictions of matching dimensions."""
        model = MultiClassLogisticRegression(
            num_classes=10, epochs=1, batch_size=16
        )
        model.fit(self.X_train[:32], self.y_train[:32])
        preds = model.predict(self.X_train[:10])

        self.assertEqual(len(preds), 10)
        self.assertTrue(all(0 <= p < 10 for p in preds))

    def test_predict_proba_sum(self):
        """Ensure output probabilities for each sample sum up to 1.0."""
        model = MultiClassLogisticRegression(
            num_classes=10, epochs=1, batch_size=16
        )
        model.fit(self.X_train[:16], self.y_train[:16])
        probs = model.predict_proba(self.X_train[:5])

        for prob_vec in probs:
            self.assertEqual(len(prob_vec), 10)
            self.assertAlmostEqual(sum(prob_vec), 1.0, places=5)

    def test_single_sample_fit(self):
        """Model should train without errors on a single sample input."""
        model = MultiClassLogisticRegression(
            num_classes=10, epochs=1, batch_size=1
        )
        X_single = [self.X_train[0]]
        y_single = [self.y_train[0]]

        model.fit(X_single, y_single)
        preds = model.predict(X_single)

        self.assertEqual(len(preds), 1)
        self.assertTrue(0 <= preds[0] < 10)

    def test_weight_matrix_dimensions(self):
        """Verify the shape of initialized weights and biases matrix."""
        num_classes = 10
        model = MultiClassLogisticRegression(
            num_classes=num_classes, epochs=1, batch_size=8
        )
        model.fit(self.X_train[:16], self.y_train[:16])

        num_features = len(self.X_train[0])
        self.assertEqual(len(model.weights), num_classes)
        self.assertEqual(len(model.biases), num_classes)
        for w_row in model.weights:
            self.assertEqual(len(w_row), num_features)


if __name__ == "__main__":
    unittest.main()