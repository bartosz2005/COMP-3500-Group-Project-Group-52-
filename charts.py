from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis import finite_series, frequency_table
from data_processing import DataValidationError
from statistical_tests import run_test

CHART_KINDS = ('Histogram', 'Bar chart', 'Scatter', 'Regression')


def _pairs(df, x, y):
    finite_series(df, x)
    finite_series(df, y)
    data = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        raise DataValidationError('No complete finite numeric pairs.')
    return data


def make_chart(df, kind, x, y=None, bins=10, top_n=20):
    if kind == 'Histogram':
        values = finite_series(df, x)
        if values.empty:
            raise DataValidationError('No finite numeric values.')
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(values, bins=bins, color='#3e71c5', edgecolor='white')
        ax.set(title=f'Distribution of {x}', xlabel=x, ylabel='Count')
    elif kind == 'Bar chart':
        f = frequency_table(df, x).head(top_n)
        if f.empty:
            raise DataValidationError('No non-missing values.')
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(f['Value'].astype(str), f['Count'], color='#3e71c5')
        ax.set(title=f'Top {len(f)} values: {x}', xlabel=x, ylabel='Count')
        ax.tick_params(axis='x', labelrotation=45)
    elif kind in ('Scatter', 'Regression'):
        if x == y or y is None:
            raise DataValidationError('Choose two different numeric variables.')
        data = _pairs(df, x, y)
        fit = run_test(df, x, y, 'Linear regression') if kind == 'Regression' else None
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.scatter(data[x], data[y], alpha=.65, color='#3e71c5', label='Observations')
        if fit is not None:
            grid = np.linspace(data[x].min(), data[x].max(), 100)
            ax.plot(grid, fit.metrics['intercept'] + fit.metrics['slope'] * grid, color='#c0392b',
                    label=f"Fit: R\u00b2 = {fit.metrics['r_squared']:.3f}")
            ax.legend()
            ax.set_title(f'{y} on {x} (linear fit)')
        else:
            ax.set_title(f'{y} vs {x}')
        ax.set(xlabel=x, ylabel=y)
    else:
        raise DataValidationError('Unknown chart type.')
    fig.tight_layout()
    return fig


def png_bytes(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    return buf.getvalue()
