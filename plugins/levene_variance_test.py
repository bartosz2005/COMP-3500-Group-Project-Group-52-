"""Example plugin: Levene's test for equal variances across groups.

Copy this file as a template. A plugin needs register() returning StatPlugin objects whose run()
receives (filtered DataFrame, variable 1, variable 2, alpha) and returns a statistical_tests.TestResult.
"""
import numpy as np
import pandas as pd
from scipy import stats
from data_processing import DataValidationError
from plugin_api import StatPlugin
from statistical_tests import TestResult, group_data


def run_levene(df, numeric, grouping, alpha):
    data, labels, groups = group_data(df, numeric, grouping)
    if len(labels) < 2:
        raise DataValidationError("Levene's test needs at least 2 groups.")
    if any(len(g) < 2 for g in groups):
        raise DataValidationError('Each group needs at least 2 valid observations.')
    if all(np.var(g, ddof=1) == 0 for g in groups):
        raise DataValidationError('All groups have zero variation.')
    result = stats.levene(*groups)
    stat, p = float(result.statistic), float(result.pvalue)
    if not np.isfinite(stat) or not np.isfinite(p):
        raise DataValidationError('The test produced an undefined result.')
    table = pd.DataFrame([{'Group': str(l), 'N': len(g), 'Mean': float(np.mean(g)),
                           'Std. dev.': float(np.std(g, ddof=1))} for l, g in zip(labels, groups)])
    verdict = ('Evidence that group variances differ.' if p < alpha
               else 'No clear evidence that group variances differ.')
    return TestResult(f"Levene's test ({numeric}, {grouping})", table,
                      f"Levene's test (median-centred): W = {stat:.6g}; p = {p:.6g}; alpha = {alpha:g}. {verdict}",
                      'Independent observations. Failing to reject does not prove equal variances.',
                      stat, p, len(data), len(df) - len(data), {}, 'W statistic')


def register():
    return StatPlugin("Levene's test (variances)", 'Compares group variances; example plugin.',
                      'group', run_levene)
