"""Regression checks for the paper's three-run mean reporting protocol."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from remora_bench.cli import main
from remora_bench.config import load
from remora_bench.io import read, rows, save, table
from remora_bench.plot import plot
from remora_bench.report import METRICS, matched_visits, report


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        variants = [dict(name='vanilla', role='baseline'), dict(name='remora', role='remora')]
        case = dict(dataset='T2I-1M', quantizer='opq-pq', recall_floor=.9, variants=variants)
        save(self.root / 'plan.json', dict(
            protocol=dict(repeats=3, queries=10000, threads=8,
                          memory_limit_gib=256, targets=[.9], timing_mode='online'),
            cases=[case]))
        self.measure('vanilla', 'baseline', 50, [100, 100, 400], [1, 1, 4], 1000)
        self.measure('vanilla', 'baseline', 100, [180, 180, 180], [2, 2, 2], 2000)
        self.measure('remora', 'remora', 50, [198, 198, 198], [1, 1, 1], 700)
        # An incomplete configuration and an instrumented diagnostic cannot win.
        self.measure('vanilla', 'baseline', 200, [10000, 10000], [1, 1], 1000)
        self.measure('vanilla', 'baseline', 50, [99999], [1], 1000, stage='diagnostic')

    def measure(self, variant, role, beam, qps, p95, visited, stage='formal'):
        for repeat, (throughput, latency) in enumerate(zip(qps, p95)):
            folder = self.root / 'runs' / 'T2I-1M' / 'opq-pq' / variant / f'{stage}-{repeat}'
            save(folder / 'session.json', dict(dataset='T2I-1M', quantizer='opq-pq',
                                               variant=variant, role=role, stage=stage))
            row = {key: 1 for key in METRICS}
            row.update(beam=beam, effective_rerank=10, repeat=repeat,
                       queries=10000, threads=8, timing_mode='online',
                       phase_timing=int(stage == 'diagnostic'), qps=throughput,
                       p95_ms=latency, recall_at_10=.9, visited=visited, peak_rss_bytes=512)
            prefix = folder / 'raw' / f'L{beam}-rep{repeat}'
            table(str(prefix) + '.metrics.csv', [row])
            Path(str(prefix) + '.complete').touch()

    def test_default_mean_drives_frontier_speedup_and_visit_matching(self):
        aggregate = report(self.root)
        self.assertEqual(len(aggregate), 3)
        baseline = next(r for r in aggregate if r['variant'] == 'vanilla' and r['beam'] == 50)
        self.assertEqual(baseline['qps'], 200)
        self.assertEqual(baseline['p95_ms'], 2)
        self.assertEqual(baseline['repeat_aggregation'], 'mean')
        equal = [r for r in rows(self.root / 'report/equal-recall.csv') if r['policy'] == 'mean']
        winner = next(r for r in equal if r['variant'] == 'vanilla')
        self.assertEqual(int(winner['beam']), 50)
        speedup = next(r for r in rows(self.root / 'report/speedup.csv') if r['policy'] == 'mean')
        self.assertAlmostEqual(float(speedup['speedup']), .99)
        match = matched_visits(self.root)[0]
        self.assertEqual(match['status'], 'MATCHED')
        self.assertEqual(match['baseline_beam'], '50')
        self.assertAlmostEqual(match['visited_reduction_percent'], 30)
        self.assertEqual(match['repeat_aggregation'], 'mean')
        phases = rows(self.root / 'report/phase-diagnostics.csv')
        self.assertEqual(len(phases), 1)
        for filename, column in [('curve-points.csv', 'plot_policy'),
                                 ('equal-recall.csv', 'policy'), ('speedup.csv', 'policy')]:
            self.assertEqual({r[column] for r in rows(self.root / 'report' / filename)}, {'mean'})

    def test_other_aggregation_policies_are_rejected(self):
        for policy in ['median', 'extrema', 'invalid']:
            with self.subTest(policy=policy):
                with self.assertRaises(ValueError):
                    report(self.root, policy)
                with self.assertRaises(ValueError):
                    plot(self.root, policy)

    def test_exactly_three_formal_repeats_are_required(self):
        plan = read(self.root / 'plan.json')
        for count in [1, 2, 4]:
            with self.subTest(repeats=count):
                plan['protocol']['repeats'] = count
                save(self.root / 'plan.json', plan)
                with self.assertRaisesRegex(ValueError, 'exactly three'):
                    report(self.root)
                config = self.root / 'config.json'
                save(config, dict(protocol=dict(repeats=count)))
                with self.assertRaisesRegex(ValueError, 'exactly three'):
                    load(config)

    def test_documented_cli_defaults_use_mean(self):
        with patch('sys.argv', ['remora-bench', 'report', '--root', str(self.root)]):
            with contextlib.redirect_stdout(io.StringIO()):
                main()
        self.assertTrue(all(r['repeat_aggregation'] == 'mean'
                            for r in rows(self.root / 'report/formal-aggregate.csv')))
        with patch('sys.argv', ['remora-bench', 'plot', '--root', str(self.root)]):
            with patch('remora_bench.plot.plot', return_value=[]) as plot:
                main()
                plot.assert_called_once_with(str(self.root), 'mean')


if __name__ == '__main__':
    unittest.main()
