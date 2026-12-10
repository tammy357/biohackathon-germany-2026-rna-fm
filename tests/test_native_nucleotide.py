"""Label alignment and RNA-level independence for the native token probe."""

import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from shared.grouped_probe import grouped_probe
from shared.nucleotide_labels import flatten_labels
from diagnostics.decodability import targets


class Labels(unittest.TestCase):
    def test_alignment_missing_and_non_default_index(self):
        rows = pd.DataFrame({'id': ['a', 'b'], 'sequence': ['ACG', 'UU'],
                             'label': [[0, 1, -1], None]}, index=[4, 9])
        result = flatten_labels(rows, 'sequence', 'label', np.array([0, 3, 5]), ignore_label=-1)
        np.testing.assert_array_equal(result['labelled'], [True, True, False, False, False])
        np.testing.assert_array_equal(result['position'], [0, 1, 2, 0, 1])
        np.testing.assert_array_equal(result['rna'], ['a', 'a', 'a', 'b', 'b'])

    def test_strings_require_explicit_json(self):
        rows = pd.DataFrame({'id': ['a'], 'sequence': ['AC'], 'label': ['[0, 1]']})
        with self.assertRaisesRegex(ValueError, 'string nucleotide labels'):
            flatten_labels(rows, 'sequence', 'label', np.array([0, 2]))
        np.testing.assert_array_equal(flatten_labels(rows, 'sequence', 'label', np.array([0, 2]),
                                                   label_format='json')['target'], [0, 1])

    def test_rejects_wrong_lengths_and_infinity(self):
        for value in ([0], [[0, 1]], [0, np.inf]):
            rows = pd.DataFrame({'id': ['a'], 'sequence': ['AC'], 'label': [value]})
            with self.assertRaises(ValueError):
                flatten_labels(rows, 'sequence', 'label', np.array([0, 2]))


class Grouped(unittest.TestCase):
    def split(self, prefix, n=5):
        groups = np.repeat([f'{prefix}{i}' for i in range(n)], 8)
        x = np.tile(np.arange(8), n).astype(float)
        return x[:, None], x + np.repeat(np.arange(n)*.01, 8), groups

    def test_rna_folds_and_interval(self):
        with patch('shared.grouped_probe.RESAMPLES', 20), patch('shared.grouped_probe.ALPHAS', np.array([1.])):
            result = grouped_probe('continuous', self.split('a'), None, self.split('b', 3))
        self.assertEqual(len(result['folds']), 5)
        for fold in result['folds']:
            self.assertFalse(set(fold['fit_rnas']) & set(fold['validation_rnas']))
        self.assertEqual(result['n_test_rnas'], 3)
        self.assertGreater(result['scores']['spearman'][0], .9)

    def test_rejects_rna_overlap(self):
        with self.assertRaisesRegex(ValueError, 'RNA appears'):
            grouped_probe('continuous', self.split('a'), None, self.split('a'))

    def test_binary_class_mapping(self):
        def binary(prefix):
            x, y, groups = self.split(prefix)
            return x, (y >= 4).astype(float)*2+3, groups
        with patch('shared.grouped_probe.RESAMPLES', 20), patch('shared.grouped_probe.ALPHAS', np.array([1.])):
            result = grouped_probe('binary', binary('a'), binary('v'), binary('b'))
        self.assertEqual(result['classes'], [3., 5.])
        self.assertGreater(result['scores']['auroc'][0], .9)

    def test_cv_refuses_class_isolated_to_one_rna(self):
        train = self.split('a')
        train = train[0], (train[2] == 'a0').astype(float), train[2]
        test = self.split('b')
        test = test[0], (test[0][:, 0] > 4).astype(float), test[2]
        with self.assertRaisesRegex(ValueError, 'CV fold lacks'):
            grouped_probe('binary', train, None, test)


class Adapter(unittest.TestCase):
    def test_local_windows_preserve_positions(self):
        path = Path(__file__).resolve().parents[1]/'models/local_window/adapter.py'
        spec = importlib.util.spec_from_file_location('local_window_test', path)
        adapter = importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
        x = adapter.encode('AUN')
        self.assertEqual(x.shape, (3, 30))
        self.assertEqual(x.dtype, np.dtype('float16'))
        np.testing.assert_array_equal(x.sum(axis=1), [5, 5, 5])
        np.testing.assert_array_equal(x, adapter.encode('at?'))
        self.assertEqual(x[0, 5], 1)  # left padding, distinct from N
        self.assertEqual(x[2, 12+4], 1)  # centre N


class MetadataProperties(unittest.TestCase):
    def bundle(self):
        rows = pd.DataFrame({'sequence': ['ACG', 'UUA'], 'library': ['x', 'y'], 'measurement': [2., 4.]})
        return {'tables': {'train': rows.copy(), 'test': rows.copy()},
                'info': {'seq_col': ['sequence']}, 'provenance': {}}

    def test_explicit_types_and_recorded_categories(self):
        bundle = self.bundle()
        result = targets(SimpleNamespace(property_column=['measurement'], categorical_property=['library']), bundle)
        self.assertEqual(result['metadata:library'][0], 'binary')
        self.assertEqual(bundle['provenance']['metadata_property_definitions']['library']['classes'], ['x', 'y'])
        np.testing.assert_array_equal(result['metadata:measurement'][1]['test'], [2., 4.])

    def test_unseen_or_missing_metadata_refused(self):
        for value in ('new', None):
            bundle = self.bundle(); bundle['tables']['test'].loc[0, 'library'] = value
            with self.assertRaises(ValueError):
                targets(SimpleNamespace(property_column=[], categorical_property=['library']), bundle)


if __name__ == '__main__':
    unittest.main()
