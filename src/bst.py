class TreeNode:
    """Represents a single node in the Binary Search Tree.
    Each node has a value and left and right nodes 
    """
    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None

class BinarySearchTree:
    """A Binary Search Tree implementation with recursive operations."""
    def __init__(self):
        self.root = None

    # --- Insertion ---
    def insert(self, value):
        """Public interface to insert a value into the BST."""
        self.root = self._insert_recursive(self.root, None)

    def _insert_recursive(self, node, value):
        # if node has no value, insert value as node value 
        #if node is None:
        #pass

        # if value less than node value, recurse in  left tree
        if value < node.value:
            pass
        # if value greater than node value, recurse in right tree
        elif value > node.value:
            pass
        # Duplicate values are ignored in standard BST

        return node

    # --- Traversal ---
    def in_order_traversal(self):
        """
        Performs in-order traversal (Left, Root, Right).
        Returns a list of values (sorted order).
        """
        result = []
        self._in_order_recursive(self.root, result)
        return result

    def _in_order_recursive(self, node, result):
        # if node exists
        if node is not None:
            # first recurse through the left tree first
            pass
            # next append node value
            pass
            # last, recurse through right tree
            pass

    def print_in_order(self):
        """Prints the values in sorted order."""
        values = None
        print("In-Order Traversal:", " -> ".join(map(str, values)))

    # --- Deletion ---
    def delete(self, value):
        """Public interface to delete a value from the BST."""
        self.root = self._delete_recursive(self.root, value)

    def _delete_recursive(self, node, value):
        # If node is None, there is nothing to delete
        if node is None:
            pass 

        # if node is not None
        # if value is less than node value, recurse the  left tree
        if value < node.value:
            node.left = None 
        # if value is greater than node value, recurse the right tree
        elif value > node.value:
            pass 
        # if value is node value, then, 
        else:
            # Case 1: Leaf node (no children)
            if node.left is None and node.right is None:
                pass

            # Case 2: Only one child - return the existing child
            if node.left is None:
                pass
            # 
            # 
                
            # Case 3: Two children
            # Find in-order successor (smallest node in right subtree)
            successor = None 
            # assign successor value to node
            pass
            # Delete the in-order successor in the right subtree 
            pass 

        return node

    def _find_min(self, node):
        """ find minimum value in a tree/ subtree, 
        by recursively searching the left sub tree """
        current = node
        while current.left is not None:
            pass 
        return current