import warnings
from io import BytesIO
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype

MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 100_000
MAX_COLUMNS = 200
CLEAN_OPERATIONS = ('Remove duplicate rows', 'Remove rows with missing values',
                    'Fill with mean', 'Fill with median')


class DataValidationError(ValueError):
    pass


def _step(progress, fraction, message):
    if progress is not None:
        progress(fraction, message)


def read_csv_bytes(content, filename='data.csv', progress=None):
    _step(progress, 0.05, 'Checking file')
    if not filename.lower().endswith('.csv'):
        raise DataValidationError('Please choose a CSV file.')
    if not content or not content.strip():
        raise DataValidationError('The file is empty.')
    if len(content) > MAX_BYTES:
        raise DataValidationError('Maximum file size is 10 MB.')
    _step(progress, 0.2, 'Reading CSV')
    try:
        df = pd.read_csv(BytesIO(content), encoding='utf-8-sig',
                         nrows=MAX_ROWS + 1, on_bad_lines='error')
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise DataValidationError(
            f'Cannot read CSV. Use UTF-8, comma-separated data with a header. {exc}') from exc
    _step(progress, 0.7, 'Validating structure')
    if df.empty:
        raise DataValidationError('The file has no data rows.')
    if len(df) > MAX_ROWS or len(df.columns) > MAX_COLUMNS:
        raise DataValidationError('Maximum 100,000 rows and 200 columns.')
    _step(progress, 0.85, 'Normalising blank cells')
    text_columns = df.select_dtypes(include='object').columns
    if len(text_columns):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            df[text_columns] = df[text_columns].replace(r'^\s*$', pd.NA, regex=True)
    _step(progress, 1.0, 'Ready')
    return df.reset_index(drop=True)


def numeric_columns(df):
    return [c for c in df if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]


def categorical_columns(df):
    numeric = set(numeric_columns(df))
    return [c for c in df if c not in numeric]


def column_profile(df):
    numeric = set(numeric_columns(df))
    return pd.DataFrame([{'Column': c, 'Type': 'number' if c in numeric else 'text/category',
        'Non-missing': int(df[c].notna().sum()), 'Missing': int(df[c].isna().sum()),
        'Missing %': 100 * df[c].isna().mean() if len(df) else 0,
        'Unique': int(df[c].nunique())} for c in df])


def clean_data(df, operation, columns):
    out = df.copy(deep=True)
    if operation == 'Remove duplicate rows':
        return out.drop_duplicates().reset_index(drop=True)
    if not columns:
        raise DataValidationError('Choose at least one column.')
    missing = [c for c in columns if c not in out.columns]
    if missing:
        raise DataValidationError(f'Unknown column(s): {missing}')
    if operation == 'Remove rows with missing values':
        return out.dropna(subset=columns).reset_index(drop=True)
    if operation not in ('Fill with mean', 'Fill with median'):
        raise DataValidationError('Unknown cleaning operation.')
    numeric = set(numeric_columns(out))
    for c in columns:
        if c not in numeric:
            raise DataValidationError('Imputation needs numeric columns.')
        valid = out[c].replace([np.inf, -np.inf], np.nan).dropna()
        if valid.empty:
            raise DataValidationError(f'{c}: no finite values for imputation.')
        replacement = valid.mean() if operation == 'Fill with mean' else valid.median()
        out[c] = out[c].fillna(replacement)
    return out


def apply_cleaning_ops(df, ops):
    for op in ops:
        df = clean_data(df, op['operation'], list(op.get('columns', [])))
    return df


def filter_data(df, category=None, values=None, number=None, lower=None, upper=None):
    out = df.copy()
    if category is not None and values is not None:
        out = out.loc[out[category].isin(values)]
    if number is not None:
        mask = out[number].notna() & np.isfinite(out[number])
        if lower is not None:
            mask &= out[number].ge(lower)
        if upper is not None:
            mask &= out[number].le(upper)
        out = out.loc[mask]
    return out


_FORMULA_PREFIXES = ('=', '+', '-', '@', '\t', '\r')


def _safe_cell(value):
    if isinstance(value, str) and value[:1] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def csv_bytes(df):
    safe = df.copy()
    for column in safe.select_dtypes(include='object').columns:
        safe[column] = safe[column].map(_safe_cell)
    return safe.to_csv(index=False).encode('utf-8-sig')
