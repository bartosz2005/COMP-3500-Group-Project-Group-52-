import numpy as np
import pandas as pd
from data_processing import DataValidationError, numeric_columns


def finite_series(df, column):
    if column not in numeric_columns(df):
        raise DataValidationError('Choose a numeric variable.')
    return df[column].replace([np.inf, -np.inf], np.nan).dropna()


def descriptive_statistics(df, columns):
    rows = {}
    for col in columns:
        s = finite_series(df, col)
        rows[col] = {'N': len(s), 'Missing': int(df[col].isna().sum()),
                     'Non-finite': int((df[col].notna() & ~np.isfinite(df[col])).sum()),
                     'Mean': s.mean(), 'Std. dev.': s.std(ddof=1),
                     'Min': s.min(), 'Q1': s.quantile(.25), 'Median': s.median(),
                     'Q3': s.quantile(.75), 'Max': s.max()}
    return pd.DataFrame(rows).rename_axis('Statistic').reset_index()


def frequency_table(df, column):
    return df[column].dropna().value_counts().rename_axis('Value').reset_index(name='Count')
