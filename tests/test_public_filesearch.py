import os
import tempfile
import unittest
from src.file_search import find_files_by_extension

class TestFileSearchPublic(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory structure for testing
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = self.temp_dir.name

        # Create nested folders
        self.sub_dir = os.path.join(self.base_path, "sub_folder")
        os.makedirs(self.sub_dir)

        # Create test files
        self.file1 = os.path.join(self.base_path, "train.csv")
        self.file2 = os.path.join(self.sub_dir, "test.csv")
        self.file3 = os.path.join(self.base_path, "readme.txt")

        for filepath in [self.file1, self.file2, self.file3]:
            with open(filepath, 'w') as f:
                f.write("sample content")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_find_csv_files(self):
        """Test finding .csv files recursively."""
        results = find_files_by_extension(self.base_path, "csv")
        
        # Verify both CSVs are found regardless of depth
        self.assertEqual(len(results), 2)
        self.assertIn(self.file1, results)
        self.assertIn(self.file2, results)

    def test_no_matches(self):
        """Test search when no matching files exist."""
        results = find_files_by_extension(self.base_path, "json")
        self.assertEqual(results, [])

if __name__ == '__main__':
    unittest.main()