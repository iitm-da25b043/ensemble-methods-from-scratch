import math
from collections import Counter

class Node:
    """Represents a node in the decision tree."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature          # Index of feature to split on
        self.threshold = threshold      # Threshold value for split
        self.left = left                # Left child (<= threshold)
        self.right = right              # Right child (> threshold)
        self.value = value              # Class label if leaf node

    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifier:
    """
    Plain Python Decision Tree supporting Gini Impurity and Information Gain (Entropy).
    """
    def __init__(self, criterion='gini', max_depth=5, min_samples_split=2):
        if criterion not in ['gini', 'information_gain']:
            raise ValueError("Criterion must be 'gini' or 'information_gain'")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    # --- Impurity Functions ---
    @staticmethod
    def gini_impurity(y):
        """Calculates Gini Impurity: 1 - sum(p_i^2)"""
        pass
        return None

    @staticmethod
    def entropy(y):
        """Calculates Entropy: -sum(p_i * log2(p_i))"""

        if not y:
            return 0.0
        
        ent = 0.0
        pass
        return ent

    def _calculate_impurity(self, y):
        if self.criterion == 'gini':
            pass
        return None

    # --- Tree Construction ---
    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):

        num_samples = None 
        num_classes = None 

        # Base Cases: Stopping Criteria
        # if (depth >= ____________ or 
        #     num_classes == ______ or 
        #     num_samples < ______________:
        #     leaf_value = _______________
        #     return Node(value=________________)

        # find the best feature to split 
        #best_feature, best_threshold = self.__________(X, y)
        
        # If best feature is not found, return most common value as node value  
        # if best_feature is None:
        #     #leaf_value = 
        #     return Node(value=_________)

        # Execute Split
        # otherwise, split the data into left and right indices, based on threshold 
        #left_idxs, right_idxs = self.________(_______________)
        #left_X, left_y = 
        #right_X, right_y = 

        # Recursive Build
        #left_child = self._build_tree(______,____________,__________)
        #right_child = _________________
        pass 
        #return Node(feature=_____________, threshold=__________, left=______________, right=_______________)
        

    def _best_split(self, X, y):
        best_gain = -1.0
        split_idx, split_thresh = None, None
        parent_impurity = self._calculate_impurity(None)
        num_features = None 

        for feat_idx in range(num_features):
            thresholds = None 
            for thresh in thresholds:
                #left_idxs, right_idxs = self._split(_________, _________, ___________)
                #if not left_idxs or not ___________:
                #    continue

                # Weighted Impurity of children
                n = None
                n_l, n_r = None, None
                y_left = None 
                y_right = None 

                # child impurity is weighted impurity of each child 
                child_impurity = None 
                gain = parent_impurity - child_impurity

                if gain > best_gain:
                    best_gain = None 
                    split_idx = None 
                    split_thresh = None 

        return split_idx, split_thresh

    @staticmethod
    def _split(X, feature_idx, threshold):
        #left_idxs = [i for i, row in enumerate(_____) if row[________] <= ___________]
        right_idxs = None 
        return None, None 

    # --- Prediction ---
    def predict(self, X):
        # return a list of predictions for observations in X
        return [self._predict_one(row, self.root) for row in X]

    def _predict_one(self, x, node):
        #if node.is_leaf():
        #    return __________

        # Otherwise, go to corresponding branch based on node value 
        #if x[node.feature] <= _______________:
        #    return self._predict_one(x, ____________)
        #return self._predict_one(x, __________)
        pass

    # --- Pruning Extensions ---
    def prune(self, X_val, y_val):
        """
        Applies reduced-error post-pruning using a validation dataset.
        Traverses the tree recursively and converts decision nodes into leaf nodes
        if doing so does not decrease validation accuracy.
        """
        # if root is none, return
        if self.root is None:
            return
        # otherwise, prune the ndoes
        #self.root = self._prune_node(_______, _______, __________)
        pass

    def _prune_node(self, node, X_val, y_val):
        # Base case: Leaf nodes cannot be pruned further
        if node.is_leaf():
            return None

        # If validation subset is empty, convert to leaf node using default value 0
        if not X_val:
            return None 

        # Split validation data into left and right branches based on node feature 
        left_idxs, right_idxs = self._split(None, None, None)
        
        X_val_left = None 
        y_val_left = None 
        X_val_right = None 
        y_val_right = None 

        # Recursively prune child subtrees first (bottom-up post-pruning)
        node.left = self._prune_node(None, None, None)
        node.right = None 

        # Evaluate current tree accuracy on validation set
        current_preds = None 
        acc_before = None

        # Evaluate hypothetical collapsed leaf node accuracy
        collapsed_value = None 
        acc_after = None

        # If collapsing into a leaf node yields equal or higher accuracy, prune
        if acc_after >= acc_before:
            return Node(value=None)
        # otherwise, return the actual node, without pruning
        return node

    def get_node_count(self):
        """Returns total number of nodes (decision + leaf) in the tree."""
        return self._count_nodes(self.root)

    def _count_nodes(self, node):
        if node is None:
            return 0
        if node.is_leaf():
            return 1
        return 1 + self._count_nodes(None) + None