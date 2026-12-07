import unittest
import numpy as np
import pandas as pd
from scipy import stats
from analysis import descriptive_statistics
from data_processing import read_csv_bytes, DataValidationError, clean_data, filter_data, csv_bytes
from statistical_tests import run_test
from reporting import ReportItem, build_report
from charts import make_chart, png_bytes
import matplotlib.pyplot as plt


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({'value': [1., 2., 4., 6., 8., 9., 10., 12., 15.],
                                'group': ['A'] * 3 + ['B'] * 3 + ['C'] * 3})

    def test_import(self):
        self.assertEqual(read_csv_bytes(b'x,y\n1,A\n2,B\n').shape, (2, 2))

    def test_empty(self):
        for raw in (b'', b'x\n'):
            with self.assertRaises(DataValidationError):
                read_csv_bytes(raw)

    def test_wrong_extension(self):
        with self.assertRaises(DataValidationError):
            read_csv_bytes(b'a\n1\n', 'data.txt')

    def test_roundtrip(self):
        pd.testing.assert_frame_equal(read_csv_bytes(csv_bytes(self.df)), self.df)

    def test_description(self):
        t = descriptive_statistics(pd.DataFrame({'x': [10, 20, 30]}), ['x']).set_index('Statistic')
        self.assertEqual(t.loc['Mean', 'x'], 20)
        self.assertEqual(t.loc['Std. dev.', 'x'], 10)
        self.assertEqual(t.loc['Q1', 'x'], 15)
        self.assertEqual(t.loc['Q3', 'x'], 25)

    def test_clean(self):
        df = pd.DataFrame({'x': [1., 3., np.nan]})
        out = clean_data(df, 'Fill with mean', ['x'])
        self.assertEqual(out.x.iloc[2], 2)
        self.assertTrue(pd.isna(df.x.iloc[2]))

    def test_filter(self):
        out = filter_data(self.df, category='group', values=['B'], number='value', lower=7, upper=10)
        self.assertEqual(list(out.value), [8., 9.])

    def test_welch_reference(self):
        r = run_test(self.df.iloc[:6], 'value', 'group', 'Welch t-test')
        expected = stats.ttest_ind([1, 2, 4], [6, 8, 9], equal_var=False)
        self.assertAlmostEqual(r.statistic, expected.statistic)
        self.assertAlmostEqual(r.pvalue, expected.pvalue)

    def test_anova_reference(self):
        r = run_test(self.df, 'value', 'group', 'One-way ANOVA')
        expected = stats.f_oneway([1, 2, 4], [6, 8, 9], [10, 12, 15])
        self.assertAlmostEqual(r.statistic, expected.statistic)
        self.assertAlmostEqual(r.pvalue, expected.pvalue)

    def test_exclusions(self):
        df = self.df.iloc[:6].copy()
        df.loc[len(df)] = [np.inf, 'A']
        df.loc[len(df)] = [4, None]
        r = run_test(df, 'value', 'group')
        self.assertEqual((r.used, r.excluded), (6, 2))

    def test_wrong_groups(self):
        with self.assertRaises(DataValidationError):
            run_test(self.df, 'value', 'group')
        with self.assertRaises(DataValidationError):
            run_test(self.df.iloc[:6], 'value', 'group', 'One-way ANOVA')

    def test_too_small(self):
        with self.assertRaises(DataValidationError):
            run_test(self.df.iloc[[0, 3]], 'value', 'group')

    def test_constant(self):
        df = pd.DataFrame({'x': [1, 1, 2, 2], 'g': ['a', 'a', 'b', 'b']})
        with self.assertRaises(DataValidationError):
            run_test(df, 'x', 'g')

    def test_report_escape(self):
        item = ReportItem('<script>alert(1)</script>', '<unsafe>', 'demo', pd.DataFrame({'x': ['<img>']}))
        html = build_report([item], 'test.csv', 1).decode()
        self.assertNotIn('<script>', html)
        self.assertIn('&lt;script&gt;', html)
        self.assertIn('&lt;img&gt;', html)

    def test_chart(self):
        fig = make_chart(self.df, 'Histogram', 'value')
        self.assertTrue(png_bytes(fig).startswith(b'\x89PNG'))
        plt.close(fig)


if __name__ == '__main__':
    unittest.main()
