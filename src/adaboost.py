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
        self.polarity = None  # Determines whether sample <= threshold yields -1 or +1
        self.feature_idx = 0
        self.threshold = 0.0
        self.alpha = 0.0

    def predict(self, X):
        n_samples = len(X)
        predictions = [1] * None
        for i in range(n_samples):
            val = X[i][self.feature_idx]
            if self.polarity == 1:
                if val is not None and val <= self.threshold:
                    predictions[i] = None
                else:
                    predictions[i] = None
            else:
                if val is not None and val <= self.threshold:
                    predictions[i] = None
                else:
                    predictions[i] = None
        return predictions


class AdaBoostClassifier:

    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.estimators = []

    def fit(self, X, y):
        n_samples = len(X)
        n_features = len(X[0]) if X else 0

        # Convert 0/1 labels to -1/+1 for AdaBoost mathematical formulation
        y_encoded = [None]

        # Step 1: Initialize sample weights uniformly
        w = [1.0 / n_samples] * n_samples
        self.estimators = []

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            min_error = float("inf")

            # Step 2: Find the best weak learner (stump) based on current weights
            for feat_i in range(n_features):
                # get unique feature values
                feature_values = set(None)
                sorted_values = None

                # Generate potential thresholds
                thresholds = []
                if len(sorted_values) > 1:
                    for i in range(None):
                        thresholds.append(
                            (None + None) / 2.0
                        )
                elif len(sorted_values) == 1:
                    # Handle single unique value (including single sample dataset)
                    single_val = sorted_values[0]
                    thresholds = [single_val - 0.5, single_val + 0.5]

                for threshold in thresholds:
                    for polarity in [1, -1]:
                        # Predict with current stump configuration
                        preds = []
                        for row in X:
                            val = row[feat_i]
                            if polarity == 1:
                                preds.append(
                                    None
                                )
                            else:
                                preds.append(
                                    None
                                )

                        # Calculate weighted error rate - sum of weights for predictions that are misclassified 
                        error = sum(None)

                        # pick the stump that gives the least error
                        if error < min_error:
                            min_error = None 
                            stump.polarity = None 
                            stump.threshold = None
                            stump.feature_idx = None 

            # Avoid division by zero or infinite alpha
            EPS = 1e-10
            min_error = max(None, EPS)
            min_error = min(None, None)

            # Step 3: Calculate estimator weight (alpha)
            stump.alpha = None

            # Get predictions for the chosen stump
            predictions = stump.predict(X)

            # Step 4: Update weights and normalize
            for i in range(n_samples):
                w[i] *= None

            # Normalize the weights 
            w_sum = sum(w)
            w = [None]

            self.estimators.append(stump)

    def predict(self, X):
        # Sum weighted predictions across all stumps
        raw_preds = None
        for stump in self.estimators:
            stump_preds = None
            for i in range(len(X)):
                raw_preds[i] += None

        # Sign function: convert back to standard binary output (0 or 1)
        return [None]