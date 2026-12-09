"""Small CPU checks for the training protocol described in REMORA.pdf."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from remora.model import read_model
from remora.pipeline import encode, load_config, prepare, train
from remora.pools import Pools
from remora.product import mm_reencode
from remora.storage import open_codes
from remora.training import checkpoint_improves, select_recoding_nodes
from remora.utils import matrix, read, save


class ResidualSource:
    """Tiny deterministic residuals; no native library or GPU is executed."""
    def __init__(self, values):
        self.base = values
        self.capacity = 8
        self.affine_audit = dict(synthetic=True)

    def residual(self, ids):
        values = np.asarray(self.base[ids]) * .125
        return torch.from_numpy(np.pad(values, ((0, 0), (0, 64 - values.shape[1]))))

    def release_pages(self):
        pass


class PaperTrainingTests(unittest.TestCase):
    def setUp(self):
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        rng = np.random.default_rng(42)
        self.base = rng.normal(size=(256, 4)).astype('f4')
        self.queries = rng.normal(size=(20000, 4)).astype('f4')
        matrix(self.root / 'base.fbin', self.base)
        matrix(self.root / 'queries.fbin', self.queries)
        for name in ['model.bin', 'codes.bin', 'graph.index']:
            (self.root / name).write_bytes(b'synthetic test input')
        native = self.root / 'native'
        native.mkdir()
        for name in ['libremora_primary_cpu.so', 'remora_capture']:
            (native / name).touch()
        self.config = dict(base='base.fbin', model='model.bin', codes='codes.bin',
                           graph='graph.index', queries='queries.fbin',
                           native_directory='native', threads=1, fit_rows=32,
                           batch_rows=8, global_epochs=1, lloyd_steps=1)

    def write_config(self, **overrides):
        path = self.root / 'config.json'
        save(path, dict(self.config, **overrides))
        return path

    def pools(self):
        result = []
        for qids, ids in [([0, 1], [np.arange(10), np.arange(2, 14)]),
                          ([8, 9], [np.arange(4, 14), np.arange(6, 18)])]:
            lengths = [len(x) for x in ids]
            exact = np.concatenate([self.base[x] @ self.queries[q] for q, x in zip(qids, ids)])
            primary = exact * .875
            result.append(Pools(qids, lengths, np.r_[0, np.cumsum(lengths)],
                                np.concatenate(ids), exact - primary, exact, primary))
        return result

    def test_paper_defaults_and_unsupported_extra_sweeps(self):
        job = load_config(self.write_config())
        self.assertEqual((job['train_queries'], job['validation_queries']), (10000, 10000))
        self.assertEqual((job['epochs'], job['full_sweeps'], job['recoding_budget']), (4, 0, 300000))
        self.assertEqual(job['beams'], [50, 75, 100, 125, 150, 200])
        self.assertIn('paper-fixed-rotation', job['training_protocol'])
        with self.assertRaisesRegex(ValueError, 'no extra assignment-only'):
            load_config(self.write_config(full_sweeps=3))

    def test_recoding_uses_supervision_mass_and_vector_id_ties(self):
        nodes = np.array([0, 2, 3, 4])
        mass = np.array([2., 0., 9., 9., 1.])
        global_ids = np.array([50, 30, 40, 10, 0])
        np.testing.assert_array_equal(select_recoding_nodes(nodes, mass, global_ids, 2), [3, 2])

    def test_validation_ties_use_lower_centered_mse(self):
        best = dict(fixed_pool_recall=.8, centered_mse=2.)
        self.assertTrue(checkpoint_improves(best, None))
        self.assertTrue(checkpoint_improves(dict(fixed_pool_recall=.8, centered_mse=1.), best))
        self.assertTrue(checkpoint_improves(dict(fixed_pool_recall=.9, centered_mse=3.), best))
        self.assertFalse(checkpoint_improves(dict(fixed_pool_recall=.7, centered_mse=0.), best))
        self.assertFalse(checkpoint_improves(best, best))

    def test_four_epoch_training_and_final_assignment_policy(self):
        config = self.write_config(train_queries=8, validation_queries=4,
                                   beams=[10, 12], recoding_budget=2)
        output = self.root / 'training'
        with patch('remora.pipeline.source', return_value=ResidualSource(self.base)):
            with patch('remora.pipeline._capture'), patch('remora.pipeline._load_captured', side_effect=lambda *args: self.pools()):
                with patch('remora.training.mm_reencode', wraps=mm_reencode) as recode:
                    train(config, output)
                    self.assertEqual(recode.call_count, 4)
                    for call in recode.call_args_list:
                        np.testing.assert_array_equal(call.args[8], [2, 3])
            deployment = encode(output)
        history = read(output / 'selected/history.json')
        self.assertEqual([r['stage'] for r in history], ['initial', 'candidate-1', 'candidate-2', 'candidate-3', 'candidate-4'])
        for previous, current in zip(history, history[1:]):
            self.assertLessEqual(current['objective']['total'], previous['objective']['total'] + 1e-5)
        selected = read(output / 'selected/training-complete.json')
        self.assertEqual(selected['full_support_sweeps'], 0)
        self.assertIn('lower centered MSE', selected['selection'])
        initial = read_model(str(output / 'shared/initial-model.npz'))
        reference = read_model(str(output / 'shared/reference-initialization/model.npz'))
        self.assertEqual(initial.model_id, reference.model_id)
        with np.load(output / 'shared/support.npz') as support:
            observed = support['nodes'].copy()
        original_codes = np.load(output / 'shared/initial-codes.npy')
        selected_codes = np.load(output / 'selected/codes.npy')
        outside_updates = np.setdiff1d(np.arange(len(selected_codes)), [2, 3])
        np.testing.assert_array_equal(selected_codes[outside_updates], original_codes[outside_updates])
        final = read_model(str(deployment / 'model.npz'))
        deployed = open_codes(deployment / 'side.bin', final)
        captured_ids = np.load(output / 'shared/candidate-node-ids.npy')
        np.testing.assert_array_equal(deployed[captured_ids], selected_codes)
        initial_all = open_codes(output / 'shared/reference-initialization/side.bin', initial)
        unseen = np.setdiff1d(np.arange(len(self.base)), captured_ids[observed])
        np.testing.assert_array_equal(deployed[unseen], initial_all[unseen])

    def test_capture_uses_the_requested_initialization_budget(self):
        for bits in [32, 96]:
            with self.subTest(bits=bits):
                job = load_config(self.write_config(bits=bits, train_queries=8,
                                                     validation_queries=4, beams=[10, 12]))
                output = self.root / f'prepared-{bits}'
                captured_bits = []
                def capture(job, root, reference):
                    captured_bits.append(read_model(str(reference / 'model.npz')).budget_bits)
                with patch('remora.pipeline.source', return_value=ResidualSource(self.base)):
                    with patch('remora.pipeline._capture', side_effect=capture):
                        with patch('remora.pipeline._load_captured', side_effect=lambda *args: self.pools()):
                            prepare(job, output)
                self.assertEqual(captured_bits, [bits])
                metadata = read(output / 'shared-complete.json')
                self.assertEqual(metadata['capture_bits'], bits)
                self.assertEqual(read_model(str(output / 'initial-model.npz')).budget_bits, bits)


if __name__ == '__main__':
    unittest.main()
