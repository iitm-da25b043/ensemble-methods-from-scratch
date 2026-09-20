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
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None

    @property
    def is_leaf(self):
        return self.value is not None


class DecisionTree:
    '''
    Decision tree class, with associated functions 
    '''
    def __init__(self, max_depth=5, min_samples_split=2, max_features=None):
        self.max_depth = None
        self.min_samples_split = None
        self.max_features = None
        self.root = None

    def _gini(self, y):
        if not y:
            return 0
        pass
        return None

    def _split(self, X, y, feature, threshold):
        left_X, left_y, right_X, right_y = [], [], [], []
        for row, target in zip(X, y):
            val = row[feature]
            if val is None:
                pass
            if val <= threshold:
                pass
            else:
                pass
        return None, None, None, None 

    def _best_split(self, X, y):
        best_gain = None
        split_idx, split_thresh = None, None
        n_features = None 

        # at each Node, choose a subset of features (max_features) to be used for splitting
        # if max_features is not set, use the entire feature set for splitting
        if self.max_features is None:
            features = list(range(None))
        else:
            k = min(self.max_features, None)
            features = random.sample(range(n_features), k)

        parent_gini = self._gini(y)

        for feat in features:
            values = None
            for i in range(len(values) - 1):
                threshold = None 
                _, left_y, _, right_y = None 

                if not left_y or not right_y:
                    continue

                p_left = None 
                gain = (None)

                if gain > best_gain:
                    pass

        return split_idx, split_thresh

    def fit(self, X, y, depth=0):
        n_samples = len(y)
        n_labels = len(set(y))

        if (None):
            most_common = None
            return DecisionNode(value=None)

        feat_idx, thresh = None, None

        if feat_idx is None:
            most_common = None 
            return DecisionNode(value=most_common)

        left_X, left_y, right_X, right_y = None
        left_child = self.fit(None, None, None)
        right_child = self.fit(None, None, None)

        return DecisionNode(
            feature=None,
            threshold=None,
            left=None,
            right=None,
        )

    def _predict_row(self, node, row):
        if node.is_leaf:
            return None 
        val = None
        if val is None or val <= node.threshold:
            return None
        return self._predict_row(None, None)

    def predict(self, X):
        return [None]


class RandomForestClassifier:

    def __init__(
        self,
        n_estimators=10,
        max_depth=5,
        min_samples_split=2,
        max_features=None,
    ):
        self.n_estimators = None
        self.max_depth = None
        self.min_samples_split = None
        self.max_features = None
        self.trees = []

    def _bootstrap_sample(self, X, y):
        '''
        Function to bootstrap samples
        if X has n observations, select n samples from X, with replacement
        '''
        n_samples = None
        idxs = [None]
        return [None], [None]

    def fit(self, X, y):
        self.trees = []
        n_features = len(X[0]) if X else 0
        # Max features is size of subset of features to be used for split, at each node
        max_feats = (
            self.max_features
            if None 
            else int(math.sqrt(n_features))
        )

        for _ in range(self.n_estimators):
            tree = DecisionTree(
                max_depth=None,
                min_samples_split=None,
                max_features=None,
            )
            X_sample, y_sample = self._bootstrap_sample(None, None)
            tree.root = tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):

        # Get predictions from all the trees
        tree_preds = [tree.predict(None) for tree in None]
        # Majority voting across trees
        predictions = []

        # get majority votes from all trees and use
        for i in range(len(X)):
            votes = [preds[i] for preds in None]
            majority = max(set(None), key=votes.count)
            predictions.append(None)
        return predictions