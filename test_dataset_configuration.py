import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from utils.dataset import _dataset_root, _load_dataset_pair


class DatasetConfigurationTest(unittest.TestCase):
    def test_configured_dataset_directory_is_created_and_used(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            configured = Path(temp_dir) / 'cache' / 'torchvision'
            args = SimpleNamespace(dataset_dir=str(configured))
            dataset_class = mock.Mock(side_effect=['train', 'test'])

            train_set, test_set = _load_dataset_pair(args, dataset_class, transform='transform')

            self.assertEqual((train_set, test_set), ('train', 'test'))
            self.assertEqual(_dataset_root(args), str(configured.resolve()))
            self.assertTrue(configured.is_dir())
            self.assertEqual(dataset_class.call_count, 2)
            self.assertEqual(dataset_class.call_args_list[0].kwargs['root'], str(configured.resolve()))
            self.assertTrue(dataset_class.call_args_list[0].kwargs['train'])
            self.assertFalse(dataset_class.call_args_list[1].kwargs['train'])

    def test_permission_error_recommends_dataset_dir_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            args = SimpleNamespace(dataset_dir=temp_dir)
            dataset_class = mock.Mock(side_effect=PermissionError('denied'))

            with self.assertRaisesRegex(PermissionError, '--dataset_dir'):
                _load_dataset_pair(args, dataset_class, transform=None)

if __name__ == '__main__':
    unittest.main()
