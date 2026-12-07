import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

import access
from charts import make_chart, png_bytes
from data_processing import DataValidationError, apply_cleaning_ops, csv_bytes, read_csv_bytes
from persistence import deserialize_session, list_local, load_local, save_local, serialize_session
from plugin_api import discover_plugins, run_plugin
from reporting import MAX_REPORT_ROWS, ReportItem, build_pdf, build_report
from scriptgen import generate_script
from statistical_tests import assumption_checks, run_test

ROOT = Path(__file__).resolve().parents[1]
NASTY = chr(39) * 3 + chr(34) * 3 + '\nimport os'


class NewTests(unittest.TestCase):
    def setUp(self):
        self.groups2 = pd.DataFrame({'v': [1., 2., 3., 3., 4., 5.], 'g': ['a'] * 3 + ['b'] * 3})
        self.groups3 = pd.DataFrame({'v': [1., 2., 3., 4., 5., 6., 7., 8., 9.], 'g': list('aaabbbccc')})

    def test_effect_sizes(self):
        welch = run_test(self.groups2, 'v', 'g', 'Welch t-test')
        self.assertAlmostEqual(welch.metrics["Cohen's d (pooled SD)"], -2.0)
        anova = run_test(self.groups3, 'v', 'g', 'One-way ANOVA')
        self.assertAlmostEqual(anova.metrics['Eta squared'], 0.9)

    def test_mann_whitney_and_kruskal_reference(self):
        mw = run_test(self.groups2, 'v', 'g', 'Mann-Whitney U')
        ref = stats.mannwhitneyu([1, 2, 3], [3, 4, 5], alternative='two-sided')
        self.assertAlmostEqual(mw.statistic, ref.statistic)
        self.assertAlmostEqual(mw.pvalue, ref.pvalue)
        kw = run_test(self.groups3, 'v', 'g', 'Kruskal-Wallis')
        ref = stats.kruskal([1, 2, 3], [4, 5, 6], [7, 8, 9])
        self.assertAlmostEqual(kw.statistic, ref.statistic)
        self.assertAlmostEqual(kw.pvalue, ref.pvalue)

    def test_nonparametric_group_rules(self):
        with self.assertRaises(DataValidationError):
            run_test(self.groups3, 'v', 'g', 'Mann-Whitney U')
        with self.assertRaises(DataValidationError):
            run_test(self.groups2, 'v', 'g', 'Kruskal-Wallis')
        same = pd.DataFrame({'v': [1.] * 6, 'g': ['a'] * 3 + ['b'] * 3})
        self.assertEqual(run_test(same, 'v', 'g', 'Mann-Whitney U').pvalue, 1.0)
        same3 = pd.DataFrame({'v': [1.] * 9, 'g': list('aaabbbccc')})
        with self.assertRaises(DataValidationError):
            run_test(same3, 'v', 'g', 'Kruskal-Wallis')

    def test_paired_tests(self):
        df = pd.DataFrame({'a': [10., 12., 9., 14., 11., 15.], 'b': [11., 15., 10., 18., 12., 18.5]})
        t = run_test(df, 'a', 'b', 'Paired t-test')
        ref = stats.ttest_rel(df.a, df.b)
        self.assertAlmostEqual(t.statistic, ref.statistic)
        self.assertAlmostEqual(t.pvalue, ref.pvalue)
        wil = run_test(df, 'a', 'b', 'Wilcoxon signed-rank')
        ref = stats.wilcoxon(df.a, df.b)
        self.assertAlmostEqual(wil.statistic, ref.statistic)
        self.assertAlmostEqual(wil.pvalue, ref.pvalue)
        self.assertEqual(t.table.shape[0], 3)

    def test_paired_exclusions_and_errors(self):
        df = pd.DataFrame({'a': [1., 2., np.nan, 4., np.inf, 9.], 'b': [2., 3., 4., 6., 7., 9.5]})
        self.assertEqual(run_test(df, 'a', 'b', 'Paired t-test').excluded, 2)
        with self.assertRaises(DataValidationError):
            run_test(df, 'a', 'a', 'Paired t-test')
        same = pd.DataFrame({'a': [1., 2., 3.], 'b': [2., 3., 4.]})
        with self.assertRaises(DataValidationError):
            run_test(same, 'a', 'b', 'Paired t-test')
        with self.assertRaises(DataValidationError):
            run_test(pd.DataFrame({'a': [1., 2.], 'b': [1., 2.]}), 'a', 'b', 'Wilcoxon signed-rank')

    def test_regression(self):
        rng = np.random.default_rng(1)
        x = np.arange(20.)
        y = 2 * x + 1 + rng.normal(0, 1, 20)
        df = pd.DataFrame({'x': x, 'y': y})
        r = run_test(df, 'x', 'y', 'Linear regression')
        ref = stats.linregress(x, y)
        self.assertAlmostEqual(r.metrics['slope'], ref.slope)
        self.assertAlmostEqual(r.metrics['r_squared'], ref.rvalue ** 2)
        self.assertAlmostEqual(r.pvalue, ref.pvalue)
        self.assertAlmostEqual(r.statistic, ref.slope / ref.stderr)
        fig = make_chart(df, 'Regression', 'x', 'y')
        self.assertTrue(png_bytes(fig).startswith(b'\x89PNG'))
        plt.close(fig)

    def test_regression_errors(self):
        with self.assertRaises(DataValidationError):
            run_test(pd.DataFrame({'x': [1., 1., 1.], 'y': [1., 2., 3.]}), 'x', 'y', 'Linear regression')
        with self.assertRaises(DataValidationError):
            run_test(pd.DataFrame({'x': [1., 2.], 'y': [1., 2.]}), 'x', 'y', 'Linear regression')
        with self.assertRaises(DataValidationError):
            run_test(pd.DataFrame({'x': [1., 2., 3.], 'y': [2., 4., 6.]}), 'x', 'y', 'Linear regression')

    def test_assumption_checks(self):
        rng = np.random.default_rng(2)
        df = pd.DataFrame({'v': rng.normal(size=40), 'g': ['a', 'b'] * 20})
        self.assertEqual(len(assumption_checks(df, 'v', 'g')), 3)
        with self.assertRaises(DataValidationError):
            assumption_checks(pd.DataFrame({'v': [1., 1.], 'g': ['a', 'b']}), 'v', 'g')

    def test_plugins(self):
        plugins, errors = discover_plugins()
        self.assertEqual(errors, [])
        levene = [p for p in plugins if 'Levene' in p.name][0]
        df = pd.DataFrame({'v': [1., 2., 3., 10., 20., 40.], 'g': ['a'] * 3 + ['b'] * 3})
        result = run_plugin(levene, df, 'v', 'g', 0.05)
        ref = stats.levene([1, 2, 3], [10, 20, 40])
        self.assertAlmostEqual(result.statistic, ref.statistic)

    def test_plugin_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'broken.py').write_text('def register(:\n')
            Path(folder, 'nofunc.py').write_text('x = 1\n')
            Path(folder, '_ignored.py').write_text('raise RuntimeError\n')
            Path(folder, 'clash.py').write_text(
                'from plugin_api import StatPlugin\n'
                'def register():\n return StatPlugin("Welch t-test","x","group",lambda *a: None)\n')
            Path(folder, 'bad_return.py').write_text(
                'from plugin_api import StatPlugin\n'
                'def register():\n return StatPlugin("Bad","x","group",lambda *a: 5)\n')
            Path(folder, 'crash.py').write_text(
                'from plugin_api import StatPlugin\n'
                'def boom(*a):\n raise ZeroDivisionError("boom")\n'
                'def register():\n return StatPlugin("Crash","x","group",boom)\n')
            plugins, errors = discover_plugins(folder)
            self.assertEqual({p.name for p in plugins}, {'Bad', 'Crash'})
            self.assertEqual(len(errors), 3)
            by_name = {p.name: p for p in plugins}
            for name in ('Bad', 'Crash'):
                with self.assertRaises(DataValidationError):
                    run_plugin(by_name[name], pd.DataFrame(), 'a', 'b')

    def test_plugins_can_be_disabled(self):
        os.environ['DATAINSIGHT_DISABLE_PLUGINS'] = '1'
        try:
            self.assertEqual(discover_plugins(), ([], []))
        finally:
            del os.environ['DATAINSIGHT_DISABLE_PLUGINS']

    def test_progress_callback(self):
        seen = []
        read_csv_bytes(b'a,b\n1,x\n2,y\n', progress=lambda f, m: seen.append(f))
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(seen[-1], 1.0)

    def test_cleaning_replay(self):
        df = pd.DataFrame({'x': [1., np.nan, 3., 3.]})
        out = apply_cleaning_ops(df, [{'operation': 'Fill with median', 'columns': ['x']},
                                      {'operation': 'Remove duplicate rows', 'columns': []}])
        self.assertEqual(list(out.x), [1., 3.])

    def test_csv_formula_protection(self):
        df = pd.DataFrame({'t': ['=1+1', '@cmd', 'normal'], 'n': [-1.5, 2, 3]})
        text = csv_bytes(df).decode('utf-8-sig')
        self.assertIn("'=1+1", text)
        self.assertIn("'@cmd", text)
        self.assertIn('-1.5', text)

    def test_session_roundtrip(self):
        raw = b'a,b\n1,x\n2,y\n3,y\n'
        table = pd.DataFrame({'Value': ['x', None], 'Count': [1, 2], 'f': [0.5, np.nan]})
        item = ReportItem('T', 'text', 'src', table, b'\x89PNGdata', 'n',
                          {'type': 'frequency', 'column': 'b', 'filters': {}})
        blob = serialize_session('f.csv', raw, [{'operation': 'Remove duplicate rows', 'columns': []}], [item])
        data = deserialize_session(blob)
        self.assertEqual(data.raw, raw)
        self.assertEqual(data.filename, 'f.csv')
        self.assertEqual(data.report[0].recipe['column'], 'b')
        self.assertEqual(data.report[0].png, b'\x89PNGdata')
        self.assertEqual(data.report[0].table.shape, (2, 3))
        self.assertTrue(pd.isna(data.report[0].table.loc[1, 'f']))

    def test_session_rejects_bad_files(self):
        good = json.loads(serialize_session('f.csv', b'a\n1\n', [], []))
        cases = [b'not json', b'[]', json.dumps({**good, 'version': 99}).encode(),
                 json.dumps({**good, 'raw_b64': '***'}).encode(),
                 json.dumps({**good, 'cleaning': [{'operation': 'os.system', 'columns': []}]}).encode(),
                 json.dumps({**good, 'report': 'x'}).encode()]
        for blob in cases:
            with self.assertRaises(DataValidationError):
                deserialize_session(blob)

    def test_local_storage_and_names(self):
        with tempfile.TemporaryDirectory() as folder:
            os.environ['DATAINSIGHT_SESSION_DIR'] = folder
            try:
                blob = serialize_session('f.csv', b'a\n1\n', [], [])
                save_local('team52', 'run-1', blob)
                self.assertEqual(list_local('team52'), ['run-1'])
                self.assertEqual(load_local('team52', 'run-1').raw, b'a\n1\n')
                for workspace, name in [('../x', 'a'), ('a', '../../b'), ('a/b', 'c'), ('', 'a'), ('a', '.hidden')]:
                    with self.assertRaises(DataValidationError):
                        save_local(workspace, name, blob)
                with self.assertRaises(DataValidationError):
                    load_local('team52', 'missing')
                self.assertEqual(list_local('../x'), [])
            finally:
                del os.environ['DATAINSIGHT_SESSION_DIR']

    def test_passcode(self):
        os.environ.pop('DATAINSIGHT_PASSCODE', None)
        self.assertFalse(access.passcode_configured())
        os.environ['DATAINSIGHT_PASSCODE'] = 'secret'
        try:
            self.assertTrue(access.passcode_configured())
            self.assertTrue(access.verify_passcode('secret'))
            self.assertFalse(access.verify_passcode('wrong'))
            self.assertFalse(access.verify_passcode(''))
        finally:
            del os.environ['DATAINSIGHT_PASSCODE']

    def test_pdf_export(self):
        from pypdf import PdfReader
        fig = make_chart(pd.DataFrame({'x': [1., 2., 3.]}), 'Histogram', 'x')
        wide = pd.DataFrame(np.arange(40.).reshape(2, 20), columns=[f'c{i}' for i in range(20)])
        long = pd.DataFrame({'Value': range(MAX_REPORT_ROWS + 50), 'Count': 1})
        items = [ReportItem('<b>Title & more</b>', 'Text <x>', 'source', wide, png_bytes(fig), 'notes'),
                 ReportItem('Long', 'many rows', 'source', long)]
        plt.close(fig)
        pdf = build_pdf(items, 'f.csv', 10)
        self.assertTrue(pdf.startswith(b'%PDF'))
        text = ' '.join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)
        self.assertIn('Title & more', text)
        self.assertIn(f'first {MAX_REPORT_ROWS} of {MAX_REPORT_ROWS + 50}', text)
        self.assertIn(f'first {MAX_REPORT_ROWS} of', build_report(items, 'f.csv', 10).decode())

    def test_script_export_reproduces_results(self):
        df = pd.read_csv(ROOT / 'sample_data' / 'demo.csv')
        filters = {'category': None, 'values': None, 'number': 'total_bill', 'lower': 10.0, 'upper': 40.0}
        items = [ReportItem('Describe', 't', 's', recipe={'type': 'describe', 'columns': ['total_bill'], 'filters': filters}),
                 ReportItem('Freq', 't', 's', recipe={'type': 'frequency', 'column': 'day', 'filters': filters}),
                 ReportItem('Chart', 't', 's', recipe={'type': 'chart', 'kind': 'Regression', 'x': 'total_bill',
                                                       'y': 'tip', 'bins': 10, 'top': 20, 'filters': filters}),
                 ReportItem('Test', 't', 's', recipe={'type': 'test', 'method': 'Welch t-test', 'var1': 'total_bill',
                                                      'var2': 'time', 'alpha': 0.05, 'filters': filters}),
                 ReportItem('Plugin', 't', 's', recipe={'type': 'test', 'method': "Levene's test (variances)",
                                                         'var1': 'total_bill', 'var2': 'time', 'alpha': 0.05,
                                                         'filters': filters}),
                 ReportItem('No recipe', 't', 's')]
        cleaning = [{'operation': 'Remove duplicate rows', 'columns': []}]
        script = generate_script('weird name; rm -rf.csv', cleaning, items)
        compile(script, 'reproduce_analysis.py', 'exec')
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'reproduce_analysis.py').write_text(script)
            csv_path = Path(folder, 'input.csv')
            csv_path.write_bytes((ROOT / 'sample_data' / 'demo.csv').read_bytes())
            env = {**os.environ, 'PYTHONPATH': str(ROOT)}
            run = subprocess.run([sys.executable, 'reproduce_analysis.py', str(csv_path)], cwd=folder,
                                 capture_output=True, text=True, env=env)
            self.assertEqual(run.returncode, 0, run.stderr)
            out = Path(folder, 'reproduced_output')
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ['step01_describe.csv', 'step02_frequency.csv', 'step03_chart.png',
                              'step04_test.csv', 'step05_test.csv'])
            view = df[(df.total_bill >= 10) & (df.total_bill <= 40)]
            first = view.time.iloc[0]
            second = 'Dinner' if first == 'Lunch' else 'Lunch'
            expected = stats.ttest_ind(view[view.time == first].total_bill,
                                       view[view.time == second].total_bill, equal_var=False)
            self.assertIn(f'{expected.statistic:.6g}', run.stdout)
            self.assertTrue(out.joinpath('step03_chart.png').read_bytes().startswith(b'\x89PNG'))
            self.assertIn('Note: 1 report item', script)

    def test_script_literal_is_data_not_code(self):
        item = ReportItem('x', 't', 's', recipe={'type': 'frequency', 'column': NASTY, 'filters': {}})
        script = generate_script('a.csv', [], [item])
        compile(script, 's.py', 'exec')
        namespace = {}
        literal = [line for line in script.splitlines() if line.startswith('RECIPE = ')][0]
        exec('import json\n' + literal, namespace)
        self.assertEqual(namespace['RECIPE']['steps'][0]['column'], NASTY)


if __name__ == '__main__':
    unittest.main()
