import csv
import math
import random
from collections import Counter

def load_csv(filepath):
    """Utility to load dataset into headers and standard Python rows."""
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        data = [row for row in reader]
    return headers, data


class DecisionNode:
    '''
    Decision node in a tree
    '''
    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        *,
        value=None,
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    @property
    def is_leaf(self):
        return self.value is not None


class DecisionTree:
    '''
    Decision tree class, with associated functions 
    '''
    def __init__(self, max_depth=5, min_samples_split=2, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.root = None

    def _gini(self, y):
        if not y:
            return 0
        pass
        counts = Counter(y)
        total = len(y)
        return 1.0 - sum((count / total) ** 2 for count in counts.values())

    def _split(self, X, y, feature, threshold):
        left_X, left_y, right_X, right_y = [], [], [], []
        for row, target in zip(X, y):
            val = row[feature]
            if val is None:
                pass
            if val <= threshold:
                left_X.append(row)
                left_y.append(target)
            else:
                right_X.append(row)
                right_y.append(target)
        return left_X, left_y, right_X, right_y 

    def _best_split(self, X, y):
        best_gain = -1
        split_idx, split_thresh = None, None
        n_features = len(X[0])

        # at each Node, choose a subset of features (max_features) to be used for splitting
        # if max_features is not set, use the entire feature set for splitting
        if self.max_features is None:
            features = list(range(n_features))
        else:
            k = min(self.max_features,n_features)
            features = random.sample(range(n_features), k)

        parent_gini = self._gini(y)

        for feat in features:
            values = sorted({row[feat] for row in X if row[feat] is not None})
            for i in range(len(values) - 1):
                threshold = (values[i] + values[i + 1]) / 2.0
                left_X, left_y, right_X, right_y = self._split(X,y,feat, threshold)

                if not left_y or not right_y:
                    continue

                p_left = len(left_y)/(len(left_y) + len(right_y))
                p_right = len(right_y)/(len(left_y) + len(right_y))
                
                gain = parent_gini - (p_left  * self._gini(left_y) + p_right * self._gini(right_y))


                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat
                    split_thresh = threshold

        return split_idx, split_thresh

    def fit(self, X, y, depth=0):
        n_samples = len(y)
        n_labels = len(set(y))

        if (depth >= self.max_depth
        or n_labels == 1
            or n_samples < self.min_samples_split
        ):
            most_common = Counter(y).most_common(1)[0][0]
            return DecisionNode(value=most_common)

        feat_idx, thresh = self._best_split(X,y)

        if feat_idx is None:
            most_common = Counter(y).most_common(1)[0][0]
            return DecisionNode(value=most_common)

        left_X, left_y, right_X, right_y = self._split(X,y,feat_idx,thresh)
        left_child = self.fit(left_X, left_y, depth+1)
        right_child = self.fit(right_X, right_y,depth+1)

        return DecisionNode(
            feature=feat_idx,
            threshold=thresh,
            left=left_child,
            right=right_child,
        )

    def _predict_row(self, node, row):
        if node.is_leaf:
            return node.value
        val = row[node.feature]
        if val is None or val <= node.threshold:
            return self._predict_row(node.left,row)
        return self._predict_row(node.right,row)

    def predict(self, X):
        return [self._predict_row(self.root, row) for row in X]


class RandomForestClassifier:

    def __init__(
        self,
        n_estimators=10,
        max_depth=5,
        min_samples_split=2,
        max_features=None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    def _bootstrap_sample(self, X, y):
        '''
        Function to bootstrap samples
        if X has n observations, select n samples from X, with replacement
        '''
        if X is None or y is None:
            return None, None
        n_samples = len(X)
        idxs = [random.randint(0, n_samples - 1) for _ in range(n_samples)]
        return [X[i] for i in idxs], [y[i] for i in idxs]

    def fit(self, X, y):
        self.trees = []
        n_features = len(X[0]) if X else 0
        # Max features is size of subset of features to be used for split, at each node
        max_feats = (
            self.max_features
            if self.max_features is not None
            else int(math.sqrt(n_features))
        )

        for _ in range(self.n_estimators):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_feats,
            )
            X_sample, y_sample = self._bootstrap_sample(X, y)
            tree.root = tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):

        # Get predictions from all the trees
        tree_preds = [tree.predict(X) for tree in self.trees]
        # Majority voting across trees
        predictions = []

        # get majority votes from all trees and use
        for i in range(len(X)):
            votes = [preds[i] for preds in tree_preds]
            majority = max(set(votes), key=votes.count)
            predictions.append(majority)
        return predictions