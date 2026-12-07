from dataclasses import dataclass, field
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from data_processing import DataValidationError, numeric_columns


@dataclass
class TestResult:
    __test__ = False
    title: str
    table: pd.DataFrame
    text: str
    assumptions: str
    statistic: float
    pvalue: float
    used: int
    excluded: int
    metrics: dict = field(default_factory=dict)
    statistic_name: str = 'statistic'


METHODS = {
    'Welch t-test': {'kind': 'group', 'groups': 'exactly 2', 'stat': 't statistic'},
    'One-way ANOVA': {'kind': 'group', 'groups': '3 or more', 'stat': 'F statistic'},
    'Mann-Whitney U': {'kind': 'group', 'groups': 'exactly 2', 'stat': 'U statistic'},
    'Kruskal-Wallis': {'kind': 'group', 'groups': '3 or more', 'stat': 'H statistic'},
    'Paired t-test': {'kind': 'paired', 'stat': 't statistic'},
    'Wilcoxon signed-rank': {'kind': 'paired', 'stat': 'W statistic'},
    'Linear regression': {'kind': 'regression', 'stat': 't statistic (slope)'},
}

GENERAL_NOTE = (' Assumptions are not verified automatically. Statistical significance does not '
                'prove causation or practical importance.')


def _need_numeric(df, *columns):
    available = set(numeric_columns(df))
    for column in columns:
        if column not in df or column not in available:
            raise DataValidationError('Choose valid numeric columns.')


def _check_alpha(alpha):
    if not 0 < alpha < 1:
        raise DataValidationError('Alpha must lie between 0 and 1.')


def _finite_pairs(df, a, b):
    mask = df[a].notna() & df[b].notna() & np.isfinite(df[a]) & np.isfinite(df[b])
    return df.loc[mask, [a, b]]


def group_data(df, numeric, grouping):
    if numeric == grouping:
        raise DataValidationError('The numeric and group variables must be different.')
    if numeric not in numeric_columns(df) or grouping not in df:
        raise DataValidationError('Choose a numeric measurement and a valid grouping column.')
    valid = df[grouping].notna() & df[numeric].notna() & np.isfinite(df[numeric])
    data = df.loc[valid, [numeric, grouping]]
    labels = data[grouping].unique().tolist()
    groups = [data.loc[data[grouping] == label, numeric].to_numpy(dtype=float) for label in labels]
    return data, labels, groups


def cohens_d(a, b):
    n1, n2 = len(a), len(b)
    pooled = np.sqrt(((n1 - 1) * np.var(a, ddof=1) + (n2 - 1) * np.var(b, ddof=1)) / (n1 + n2 - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else float('nan')


def eta_squared(groups):
    everything = np.concatenate(groups)
    grand = everything.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    total = ((everything - grand) ** 2).sum()
    return float(between / total) if total > 0 else float('nan')


def _decision(p, alpha):
    return ('Reject the equal-means null hypothesis.' if p < alpha else
            'Do not reject the null hypothesis; this does not establish that the groups are equal.')


def _run_group(df, numeric, grouping, method, alpha):
    data, labels, groups = group_data(df, numeric, grouping)
    two = method in ('Welch t-test', 'Mann-Whitney U')
    if two and len(labels) != 2:
        raise DataValidationError(f'{method} requires exactly 2 groups after exclusions.')
    if not two and len(labels) < 3:
        raise DataValidationError(f'This app requires at least 3 groups for {method}; '
                                  'use the two-group test for 2 groups.')
    if any(len(g) < 2 for g in groups):
        raise DataValidationError('Each group needs at least 2 valid numeric observations.')
    parametric = method in ('Welch t-test', 'One-way ANOVA')
    if parametric and all(np.var(g, ddof=1) == 0 for g in groups):
        raise DataValidationError('All groups have zero within-group variation; this test is not supported.')
    metrics = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            if method == 'Welch t-test':
                res = stats.ttest_ind(groups[0], groups[1], equal_var=False, alternative='two-sided')
                metrics = {f'Mean difference ({labels[0]} - {labels[1]})': float(groups[0].mean() - groups[1].mean()),
                           "Cohen's d (pooled SD)": cohens_d(groups[0], groups[1])}
            elif method == 'One-way ANOVA':
                res = stats.f_oneway(*groups)
                metrics = {'Eta squared': eta_squared(groups)}
            elif method == 'Mann-Whitney U':
                res = stats.mannwhitneyu(groups[0], groups[1], alternative='two-sided')
                n1, n2 = len(groups[0]), len(groups[1])
                metrics = {f'Rank-biserial correlation ({labels[0]} vs {labels[1]})':
                           float(2 * res.statistic / (n1 * n2) - 1)}
            else:
                res = stats.kruskal(*groups)
                metrics = {'Epsilon squared (H/(n-1))': float(res.statistic / (len(data) - 1))}
        except ValueError as exc:
            raise DataValidationError(f'The test could not be calculated: {exc}') from exc
    stat, p = float(res.statistic), float(res.pvalue)
    if not np.isfinite(stat) or not np.isfinite(p):
        raise DataValidationError('The test produced an undefined result. Check sample sizes and variation.')
    rows = [{'Group': str(l), 'N': len(g), 'Mean': float(np.mean(g)),
             'Median': float(np.median(g)), 'Std. dev.': float(np.std(g, ddof=1))}
            for l, g in zip(labels, groups)]
    table = pd.DataFrame(rows)
    name = METHODS[method]['stat']
    text = (f'{method}: {numeric} grouped by {grouping}. {name.split()[0]} = {stat:.6g}; '
            f'p = {p:.6g}; alpha = {alpha:g}. {_decision(p, alpha)}')
    if method in ('One-way ANOVA', 'Kruskal-Wallis') and p < alpha:
        text += ' At least one group differs; this does not identify which groups differ.'
    if method == 'Welch t-test':
        assumptions = ('Independent observations and groups; approximately normal populations or an adequate '
                       'large-sample justification; check influential outliers. Equal variances are not required. '
                       'Two-sided Welch independent-samples test, not a paired test.')
    elif method == 'One-way ANOVA':
        assumptions = ('Independent observations; approximately normal within-group populations; equal population '
                       'variances. Classical one-way ANOVA; no post-hoc comparisons are performed.')
    elif method == 'Mann-Whitney U':
        assumptions = ('Independent observations and groups. It compares rank distributions; it is a test of means '
                       'or medians only if the two distributions have similar shape. Not a paired test.')
    else:
        assumptions = ('Independent observations and groups. It compares rank distributions; interpreting it as a '
                       'median comparison needs similarly shaped distributions. No post-hoc comparisons are performed.')
    if caught:
        assumptions += ' Library warning(s): ' + '; '.join(str(w.message) for w in caught) + '.'
    return TestResult(f'{method} ({numeric}, {grouping})', table, text, assumptions + GENERAL_NOTE,
                      stat, p, len(data), len(df) - len(data), metrics, name)


def _run_paired(df, a, b, method, alpha):
    if a == b:
        raise DataValidationError('Choose two different numeric columns.')
    _need_numeric(df, a, b)
    data = _finite_pairs(df, a, b)
    if len(data) < 2:
        raise DataValidationError('At least 2 complete finite pairs are required.')
    x, y = data[a].to_numpy(float), data[b].to_numpy(float)
    diff = x - y
    metrics = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            if method == 'Paired t-test':
                if np.std(diff, ddof=1) == 0:
                    raise DataValidationError('All paired differences are identical; the test is not supported.')
                res = stats.ttest_rel(x, y)
                metrics = {f'Mean difference ({a} - {b})': float(diff.mean()),
                           "Cohen's d (paired differences)": float(diff.mean() / np.std(diff, ddof=1))}
            else:
                if np.all(diff == 0):
                    raise DataValidationError('All paired differences are zero; the test is not supported.')
                res = stats.wilcoxon(x, y)
                metrics = {f'Median difference ({a} - {b})': float(np.median(diff))}
        except ValueError as exc:
            raise DataValidationError(f'The test could not be calculated: {exc}') from exc
    stat, p = float(res.statistic), float(res.pvalue)
    if not np.isfinite(stat) or not np.isfinite(p):
        raise DataValidationError('The test produced an undefined result.')
    table = pd.DataFrame([{'Variable': v, 'N': len(arr), 'Mean': float(arr.mean()),
                           'Median': float(np.median(arr)), 'Std. dev.': float(np.std(arr, ddof=1))}
                          for v, arr in ((a, x), (b, y), (f'{a} - {b}', diff))])
    name = METHODS[method]['stat']
    text = (f'{method}: {a} versus {b}. {name.split()[0]} = {stat:.6g}; p = {p:.6g}; alpha = {alpha:g}. '
            f'{"Reject" if p < alpha else "Do not reject"} the null hypothesis of no systematic difference.')
    assumptions = ('Each row must contain two measurements from the same unit, such as before/after values; '
                   'pairs must be independent of one another. ')
    assumptions += ('Differences should be approximately normal or the sample sufficiently large.'
                    if method == 'Paired t-test' else
                    'Differences should be symmetric about their median for a median interpretation.')
    if caught:
        assumptions += ' Library warning(s): ' + '; '.join(str(w.message) for w in caught) + '.'
    return TestResult(f'{method} ({a}, {b})', table, text, assumptions + GENERAL_NOTE,
                      stat, p, len(data), len(df) - len(data), metrics, name)


def _run_regression(df, x_name, y_name, alpha):
    if x_name == y_name:
        raise DataValidationError('Choose two different numeric columns.')
    _need_numeric(df, x_name, y_name)
    data = _finite_pairs(df, x_name, y_name)
    if len(data) < 3:
        raise DataValidationError('At least 3 complete finite pairs are required for regression.')
    x, y = data[x_name].to_numpy(float), data[y_name].to_numpy(float)
    if np.ptp(x) == 0:
        raise DataValidationError('The predictor has no variation; regression is not defined.')
    res = stats.linregress(x, y)
    if res.stderr == 0 or not np.isfinite(res.stderr):
        raise DataValidationError('Perfect fit or insufficient variation: the slope standard error is zero.')
    stat = float(res.slope / res.stderr)
    p = float(res.pvalue)
    metrics = {'slope': float(res.slope), 'intercept': float(res.intercept), 'r': float(res.rvalue),
               'r_squared': float(res.rvalue ** 2), 'stderr': float(res.stderr)}
    table = pd.DataFrame([{'Quantity': k, 'Value': v} for k, v in [
        ('Slope', metrics['slope']), ('Intercept', metrics['intercept']), ('Correlation r', metrics['r']),
        ('R squared', metrics['r_squared']), ('Slope standard error', metrics['stderr']), ('N', len(data))]])
    text = (f'Simple linear regression of {y_name} on {x_name}: slope = {res.slope:.6g}, '
            f'R squared = {metrics["r_squared"]:.6g}, p = {p:.6g} (two-sided test that the slope is 0; '
            f'alpha = {alpha:g}). {"The slope is statistically distinguishable from 0." if p < alpha else "No statistically distinguishable slope was found."}')
    assumptions = ('Approximately linear relationship; independent observations; residuals roughly normal with '
                   'similar spread; check influential points and extrapolation. A regression slope describes '
                   'association, not causation.')
    return TestResult(f'Linear regression ({y_name} on {x_name})', table, text, assumptions + GENERAL_NOTE,
                      stat, p, len(data), len(df) - len(data), metrics, METHODS['Linear regression']['stat'])


def run_test(df, numeric, grouping, method='Welch t-test', alpha=0.05):
    if method not in METHODS:
        raise DataValidationError('Unsupported test.')
    _check_alpha(alpha)
    kind = METHODS[method]['kind']
    if kind == 'group':
        return _run_group(df, numeric, grouping, method, alpha)
    if kind == 'paired':
        return _run_paired(df, numeric, grouping, method, alpha)
    return _run_regression(df, numeric, grouping, alpha)


def assumption_checks(df, numeric, grouping, alpha=0.05):
    _, labels, groups = group_data(df, numeric, grouping)
    rows = []
    usable = [g for g in groups if len(g) >= 2]
    if len(usable) >= 2 and not all(np.var(g, ddof=1) == 0 for g in usable):
        stat, p = stats.levene(*usable)
        rows.append({'Check': 'Levene (median-centred): equal variances', 'Group': 'all',
                     'Statistic': float(stat), 'p-value': float(p),
                     'Reading': 'Evidence of unequal variances' if p < alpha else 'No clear evidence against equal variances'})
    for label, g in zip(labels, groups):
        if 3 <= len(g) <= 5000 and np.ptp(g) > 0:
            stat, p = stats.shapiro(g)
            rows.append({'Check': 'Shapiro-Wilk: normality', 'Group': str(label), 'Statistic': float(stat),
                         'p-value': float(p),
                         'Reading': 'Evidence of non-normality' if p < alpha else 'No clear evidence against normality'})
    if not rows:
        raise DataValidationError('Not enough data for diagnostics.')
    return pd.DataFrame(rows)
