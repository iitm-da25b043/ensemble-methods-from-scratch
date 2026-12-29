import csv
import math


def load_csv(filepath):
    """Utility to load dataset into headers and standard Python rows."""
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        data = [row for row in reader]
    return headers, data


class DecisionStump:
    """A single-level decision tree (weak learner) for AdaBoost."""

    def __init__(self):
        self.polarity = -1  # Determines whether sample <= threshold yields -1 or +1
        self.feature_idx = 0
        self.threshold = 0.0
        self.alpha = 0.0

    def predict(self, X):
        n_samples = len(X)
        predictions = [1] * n_samples
        for i in range(n_samples):
            val = X[i][self.feature_idx]
            if val is not None and val <= self.threshold:
                predictions[i] = self.polarity
            else:
                predictions[i] = -self.polarity

        return predictions


class AdaBoostClassifier:

    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.estimators = []

    def fit(self, X, y):
        n_samples = len(X)
        if n_samples == 0:
            return self

        n_features = len(X[0]) if X else 0

        # Convert 0/1 labels to -1/+1 for AdaBoost mathematical formulation
        y_encoded = [2 * int(label) - 1 for label in y]

        # Step 1: Initialize sample weights uniformly
        w = [1.0 / n_samples] * n_samples
        self.estimators = []

        for _ in range(self.n_estimators):
            best_stump = None
            min_error = float("inf")

            # Step 2: Find the best weak learner (stump) based on current weights
            for feat_i in range(n_features):
                feature_values = sorted({row[feat_i] for row in X if row[feat_i] is not None})
                thresholds = []

                if len(feature_values) > 1:
                    for i in range(len(feature_values) - 1):
                        thresholds.append((feature_values[i] + feature_values[i + 1]) / 2.0)
                elif len(feature_values) == 1:
                    single_val = feature_values[0]
                    thresholds = [single_val - 0.5, single_val + 0.5]

                for threshold in thresholds:
                        for polarity in (1, -1):
                            stump = DecisionStump()
                            stump.feature_idx = feat_i
                            stump.threshold = threshold
                            stump.polarity = polarity
                            preds = stump.predict(X)

                            error = sum(w[i] for i in range(n_samples) if preds[i] != y_encoded[i])

                            if error < min_error:
                                min_error = error
                                best_stump = stump

            if best_stump is None:
                break

            stump = best_stump
            # Step 3: Calculate estimator weight (alpha)
            EPS = 1e-10
            error = min_error
            error = min(max(error, EPS), 1.0 - EPS)
            stump.alpha = 0.5 * math.log((1.0 - error) / error)

            # Get predictions for the chosen stump
            predictions = stump.predict(X)

            # Step 4: Update weights and normalize
            for i in range(n_samples):
                w[i] *= math.exp(-stump.alpha * y_encoded[i] * predictions[i])

            # Normalize the weights
            w_sum = sum(w)
            w = [i / w_sum for i in w]

            self.estimators.append(stump)

    def predict(self, X):
        # Sum weighted predictions across all stumps
        raw_preds = [0.0] * len(X)
        for stump in self.estimators:
            stump_preds = stump.predict(X)
            for i in range(len(X)):
                raw_preds[i] += stump_preds[i] * stump.alpha

        # Sign function: convert back to standard binary output (0 or 1)
        return [1 if value >= 0 else 0 for value in raw_preds]
