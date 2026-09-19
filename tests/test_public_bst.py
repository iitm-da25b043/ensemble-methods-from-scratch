import unittest
from src.bst import BinarySearchTree

class TestBSTPublic(unittest.TestCase):

    def setUp(self):
        self.bst = BinarySearchTree()

    def test_insert_and_in_order_traversal(self):
        """Test inserting elements and checking if in-order traversal is sorted."""
        values = [50, 30, 70, 20, 40, 60, 80]
        for v in values:
            self.bst.insert(v)

        expected = [20, 30, 40, 50, 60, 70, 80]
        self.assertEqual(self.bst.in_order_traversal(), expected)

    def test_delete_leaf_node(self):
        """Test deleting a node with no children."""
        for v in [50, 30, 70, 20]:
            self.bst.insert(v)

        self.bst.delete(20)
        self.assertEqual(self.bst.in_order_traversal(), [30, 50, 70])

    def test_delete_node_with_one_child(self):
        """Test deleting a node with one child."""
        for v in [50, 30, 70, 20]:
            self.bst.insert(v)

        self.bst.delete(30)
        self.assertEqual(self.bst.in_order_traversal(), [20, 50, 70])

    def test_delete_node_with_two_children(self):
        """Test deleting a node with two children."""
        for v in [50, 30, 70, 20, 40]:
            self.bst.insert(v)

        self.bst.delete(30)
        self.assertEqual(self.bst.in_order_traversal(), [20, 40, 50, 70])

if __name__ == '__main__':
    unittest.main()