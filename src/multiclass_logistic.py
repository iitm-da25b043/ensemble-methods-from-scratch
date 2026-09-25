import csv
import math
import random


def load_csv(filepath):
    """Utility to load dataset into headers and standard Python rows."""
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        data = [row for row in reader]
    return headers, data


class MultiClassLogisticRegression:

    def __init__(
        self,
        num_classes=10,
        learning_rate=0.01,
        epochs=10,
        batch_size=32,
        l2_reg=0.01,
    ):
        self.num_classes = num_classes
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_reg = l2_reg
        self.weights = []  # Matrix of shape (num_classes, num_features)
        self.biases = []  # Vector of shape (num_classes,)

    def _softmax(self, logits):
        """Computes numerically stable Softmax for a single vector of logits."""
        max_logit = max(logits)
        exps = [math.exp(logit - max_logit) for logit in logits]
        sum_exps = sum(exps)
        return [exp / sum_exps for exp in exps]

    def fit(self, X, y):
        n_samples = len(X)
        n_features = len(X[0]) if X else 0

        # Initialize weights and biases to small random values
        random.seed(42)
        # Weights in a 2D vector with as as many rows as number of classes
        # and as many columns as features
        self.weights = [
            [random.gauss(0, 0.01) for _ in range(n_features)]
            for _ in range(self.num_classes)
        ]
        # biases is a vector with as many rows and number of classes
        self.biases = [0.0] * self.num_classes

        # One-hot encode targets
        y_one_hot = []
        for label in y:
            one_hot = [0.0] * self.num_classes
            one_hot[label] = 1.0
            y_one_hot.append(one_hot)

        indices = list(range(n_samples))

        for _ in range(self.epochs):
            random.shuffle(indices)

            # Batch gradient descent 
            for start_idx in range(0, n_samples, self.batch_size):
                batch_indices = indices[
                    start_idx : start_idx + self.batch_size
                ]
                current_batch_size = len(batch_indices)

                # Initialize gradients for batch
                dW = [
                    [0.0 for _ in range(n_features)]
                    for _ in range(self.num_classes)
                ]
                db = [0.0] * self.num_classes

                for idx in batch_indices:
                    x_i = X[idx]
                    y_i = y_one_hot[idx]

                    # Forward pass: Compute logits (z = W * x + b)
                    logits = [
                        sum(
                            self.weights[c][j] * x_i[j]
                            for j in range(n_features)
                        )
                        + self.biases[c]
                        for c in range(self.num_classes)
                    ]

                    probs = self._softmax(logits)

                    # Compute gradients (Error = Prob - OneHot)
                    # for each class
                    for c in range(self.num_classes):
                        error = probs[c] - y_i[c]
                        db[c] += error
                        for j in range(n_features):
                            dW[c][j] += error * x_i[j]

                # Update weights and biases with L2 Regularization
                for c in range(self.num_classes):
                    self.biases[c] -= self.lr * db[c] / current_batch_size

                    for j in range(n_features):
                        grad = (dW[c][j] / current_batch_size) + (
                            self.l2_reg * self.weights[c][j]
                        )
                        self.weights[c][j] -= self.lr * grad

    def predict_proba(self, X):
        """Returns probability distribution across classes for each row."""
        n_features = len(X[0]) if X else 0
        probabilities = []
        for x_i in X:
            logits = [
                sum(
                    self.weights[c][j] * x_i[j]
                    for j in range(n_features)
                )
                + self.biases[c]
                for c in range(self.num_classes)
            ]
            probabilities.append(self._softmax(logits))
        return probabilities

    def predict(self, X):
        """Returns predicted class index (argmax) for each row."""
        probabilities = self.predict_proba(X)
        return [
            prob.index(max(prob)) for prob in probabilities
        ]