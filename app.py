import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import access
from data_processing import (read_csv_bytes, DataValidationError, numeric_columns, categorical_columns,
    column_profile, clean_data, apply_cleaning_ops, filter_data, csv_bytes, CLEAN_OPERATIONS)
from analysis import descriptive_statistics, frequency_table
from charts import make_chart, png_bytes, CHART_KINDS
from statistical_tests import run_test, assumption_checks, METHODS
from plugin_api import discover_plugins, run_plugin
from reporting import ReportItem, build_report, build_pdf
from persistence import (serialize_session, deserialize_session, save_local, load_local, list_local)
from scriptgen import generate_script

st.set_page_config(page_title='DataInsight 3.0', layout='wide')
state = st.session_state


def show_df(frame):
    try:
        st.dataframe(frame, width='stretch', hide_index=True)
    except Exception:
        st.dataframe(frame, use_container_width=True, hide_index=True)


def problem(message):
    st.toast(message)
    st.error(message)


@st.cache_resource
def load_plugins():
    return discover_plugins()


if access.passcode_configured() and not state.get('authed'):
    st.title('DataInsight')
    entered = st.text_input('Access passcode', type='password')
    if st.button('Unlock'):
        if access.verify_passcode(entered):
            state.authed = True
            st.rerun()
        time.sleep(1)
        problem('Incorrect passcode.')
    st.stop()

st.title('DataInsight 3.0')
st.caption('Data • Describe • Charts • Tests • Report')
st.info('Use public or synthetic data. Working data lives in server memory for this session unless you save it. '
        'Saved sessions are plain files without encryption.')
if 'report_items' not in state:
    state.report_items = []
    state.cleaning = []
    state.report_rev = 0


def bump():
    state.report_rev = state.get('report_rev', 0) + 1


plugins, plugin_errors = load_plugins()
plugin_map = {p.name: p for p in plugins}

st.sidebar.header('Workspace')
workspace = st.sidebar.text_input('Workspace name', value='default', key='workspace',
                                  help='Folder name for saved sessions. Letters, digits, - and _.')
if not access.valid_name(workspace):
    st.sidebar.warning('Use 1-40 letters, digits, hyphens or underscores.')
with st.sidebar.expander('Load a saved session'):
    saved_names = list_local(workspace)
    if saved_names:
        chosen = st.selectbox('Saved sessions', saved_names)
        if st.button('Load selected session'):
            try:
                loaded = load_local(workspace, chosen)
                state.override = {'raw': loaded.raw, 'filename': loaded.filename, 'cleaning': loaded.cleaning,
                                  'report': loaded.report, 'applied': False}
                state.pop('token', None)
                st.rerun()
            except DataValidationError as exc:
                problem(str(exc))
    else:
        st.caption('No saved sessions in this workspace.')
    uploaded_session = st.file_uploader('Or restore a downloaded session file', type=['json'], key='session_file')
    if uploaded_session is not None and st.button('Restore uploaded session'):
        try:
            loaded = deserialize_session(uploaded_session.getvalue())
            state.override = {'raw': loaded.raw, 'filename': loaded.filename, 'cleaning': loaded.cleaning,
                              'report': loaded.report, 'applied': False}
            state.pop('token', None)
            st.rerun()
        except DataValidationError as exc:
            problem(str(exc))
if state.get('override') is not None:
    st.sidebar.info('A loaded session is active. File upload is ignored until you close it.')
    if st.sidebar.button('Close loaded session'):
        state.pop('override', None)
        state.pop('token', None)
        st.rerun()

upload = st.file_uploader('Open CSV (UTF-8; comma-separated; maximum 10 MB)', type=['csv'])
override = state.get('override')
if override is not None:
    raw, filename, source_name = override['raw'], override['filename'], 'data.csv'
elif upload is not None:
    raw, filename, source_name = upload.getvalue(), upload.name, upload.name
else:
    if not st.checkbox('Use bundled synthetic sample', value=True):
        st.stop()
    raw = Path(__file__).with_name('sample_data').joinpath('demo.csv').read_bytes()
    filename, source_name = 'demo.csv (synthetic)', 'data.csv'

token = hashlib.sha256(raw).hexdigest()
if state.get('token') != token:
    bar = st.progress(0.0, text='Starting')
    try:
        data = read_csv_bytes(raw, source_name, progress=lambda fraction, message: bar.progress(fraction, text=message))
    except DataValidationError as exc:
        bar.empty()
        problem(str(exc))
        st.stop()
    bar.empty()
    working, cleaning, items = data.copy(deep=True), [], []
    if override is not None and not override['applied']:
        try:
            working = apply_cleaning_ops(working, override['cleaning'])
        except DataValidationError as exc:
            state.pop('override', None)
            problem(f'The saved session could not be replayed: {exc}')
            st.stop()
        cleaning, items = list(override['cleaning']), list(override['report'])
        override['applied'] = True
    state.original, state.working, state.raw = data.copy(deep=True), working, raw
    state.token, state.version = token, 0
    state.cleaning, state.report_items = cleaning, items
    state.pop('last_test', None)
    bump()

if st.sidebar.button('Reset data and report'):
    state.working = state.original.copy(deep=True)
    state.version += 1
    state.report_items, state.cleaning = [], []
    state.pop('last_test', None)
    bump()
    st.rerun()

df = state.working
prefix = f'{token[:10]}_{state.version}'
nums = numeric_columns(df)
cats = categorical_columns(df)

st.sidebar.header('Analysis filters')
cat = st.sidebar.selectbox('Category column', [None] + cats,
                           format_func=lambda c: 'No filter' if c is None else c, key='cat_' + prefix)
values = None
if cat is not None:
    options = df[cat].dropna().unique().tolist()
    values = st.sidebar.multiselect('Included values', options, default=options, key=f'vals_{prefix}_{cat}')
num = st.sidebar.selectbox('Numeric range', [None] + nums,
                           format_func=lambda c: 'No filter' if c is None else c, key='num_' + prefix)
lo = hi = None
if num is not None:
    finite = df[num].replace([np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        st.sidebar.warning('No finite values; no rows will match.')
        lo, hi = 1., 0.
    else:
        lo = st.sidebar.number_input('Minimum inclusive', value=float(finite.min()), key=f'lo_{prefix}_{num}')
        hi = st.sidebar.number_input('Maximum inclusive', value=float(finite.max()), key=f'hi_{prefix}_{num}')
    if lo > hi:
        st.sidebar.warning('Minimum exceeds maximum.')
view = filter_data(df, cat, values, num, lo, hi)
st.sidebar.caption('Filters affect statistics, charts, tests and dataset export. Cleaning uses all working rows. '
                   'Active filters exclude missing filter values.')
filters = {'category': cat, 'values': values, 'number': num, 'lower': lo, 'upper': hi}
filter_info = f'Category={cat!r}, included={values!r}; numeric={num!r}, bounds=[{lo}, {hi}]'
cleaning_text = '; '.join(f"{c['operation']} {c['columns']}" for c in state.cleaning) or 'none'
source = (f'File: {filename}; revision {state.version}; selected rows: {len(view)} / {len(df)}. '
          f'{filter_info}. Cleaning: {cleaning_text}')
context = hashlib.sha256((prefix + filter_info).encode()).hexdigest()[:16]
st.write(f'{filename} | {len(df):,} working rows | {len(df.columns)} columns | {len(view):,} filtered rows')
if view.empty:
    st.warning('No matching rows. Disable or adjust filters to run analysis.')

def add_item(item):
    state.report_items.append(item)
    bump()
    st.toast('Added to report')
    st.success(f'Added to report. Current items: {len(state.report_items)}')


def memo(kind, builder):
    key = (kind, state.report_rev)
    cached = state.get('memo_' + kind)
    if cached and cached[0] == key:
        return cached[1]
    value = builder()
    state['memo_' + kind] = (key, value)
    return value


with st.sidebar.expander('Save this session'):
    session_name = st.text_input('Session name', value='my-analysis', key='session_name')
    if st.button('Save to local workspace'):
        try:
            path = save_local(workspace, session_name,
                              serialize_session(filename, state.raw, state.cleaning, state.report_items))
            st.toast(f'Saved {path.name}')
            st.success(f'Saved {path.name} in workspace "{workspace}".')
        except DataValidationError as exc:
            problem(str(exc))
    st.download_button('Download session file',
                       memo('session', lambda: serialize_session(filename, state.raw, state.cleaning, state.report_items)),
                       'datainsight_session.json', 'application/json')


data_tab, describe_tab, charts_tab, tests_tab, report_tab = st.tabs(['Data', 'Describe', 'Charts', 'Tests', 'Report'])

with data_tab:
    st.subheader('Column profile (full working dataset)')
    show_df(column_profile(df))
    st.subheader('Filtered data preview (first 100 rows)')
    sort = st.selectbox('Sort column', [None] + list(df.columns),
                        format_func=lambda c: 'Original order' if c is None else c)
    asc = st.checkbox('Ascending', value=True)
    displayed = view
    if sort is not None:
        try:
            displayed = view.sort_values(sort, ascending=asc, na_position='last')
        except TypeError:
            st.warning('Mixed types cannot be sorted. Keeping original order.')
    show_df(displayed.head(100))
    st.download_button('Download filtered dataset', csv_bytes(displayed), 'filtered.csv', 'text/csv')
    with st.expander('Clean full working dataset'):
        st.caption('Applying a change clears report items and resets filters to avoid mixing dataset revisions.')
        op = st.selectbox('Operation', list(CLEAN_OPERATIONS))
        choices = nums if op.startswith('Fill') else list(df.columns)
        columns = (st.multiselect('Cleaning columns', choices, key=f'clean_cols_{prefix}_{op}')
                   if op != 'Remove duplicate rows' else [])
        try:
            proposed = clean_data(df, op, columns)
            st.write(f'Rows before: {len(df)}; after: {len(proposed)}. '
                     f'Missing cells before: {df.isna().sum().sum()}; after: {proposed.isna().sum().sum()}.')
            show_df(proposed.head(10))
            confirm = st.checkbox('Confirm operation and clear report', key=f'confirm_{prefix}_{op}_{columns}')
            if st.button('Apply cleaning', disabled=not confirm):
                state.working = proposed
                state.cleaning.append({'operation': op, 'columns': list(columns)})
                state.version += 1
                state.report_items = []
                state.pop('last_test', None)
                bump()
                st.rerun()
        except DataValidationError as exc:
            st.info(str(exc))

with describe_tab:
    st.subheader('Descriptive statistics')
    selected = st.multiselect('Numeric variables', nums, default=nums, key='describe_' + prefix)
    if selected and not view.empty:
        table = descriptive_statistics(view, selected)
        show_df(table)
        notes = ('N counts finite values. Missing and infinite values are excluded. Sample standard deviation '
                 'uses n-1; it needs at least 2 values. Quartiles use pandas linear interpolation. '
                 'Blank results mean not available.')
        st.caption(notes)
        st.download_button('Download summary CSV', csv_bytes(table), 'summary.csv', 'text/csv')
        if st.button('Add descriptive statistics to report'):
            add_item(ReportItem('Descriptive statistics', 'Summary of selected numeric variables.', source,
                                table.copy(), notes=notes,
                                recipe={'type': 'describe', 'columns': list(selected), 'filters': filters}))
    else:
        st.info('Select numeric variables and ensure at least one row matches.')
    st.subheader('Frequency table')
    fcol = st.selectbox('Column', list(df.columns), key='freq_' + prefix)
    if not view.empty:
        freq = frequency_table(view, fcol)
        show_df(freq)
        st.caption('Missing values are excluded.')
        if st.button('Add frequency table to report'):
            add_item(ReportItem(f'Frequency: {fcol}', 'Non-missing value counts.', source, freq.copy(),
                                recipe={'type': 'frequency', 'column': fcol, 'filters': filters}))

with charts_tab:
    kind = st.selectbox('Chart', list(CHART_KINDS))
    options = list(df.columns) if kind == 'Bar chart' else nums
    if not options or view.empty:
        st.info('This chart needs suitable columns and matching data.')
    else:
        two_var = kind in ('Scatter', 'Regression')
        x = st.selectbox('X / variable', options, key='chart_x_' + kind + '_' + prefix)
        y = None
        if two_var:
            others = [c for c in nums if c != x]
            if others:
                y = st.selectbox('Y', others, key='chart_y_' + kind + '_' + prefix)
        bins = st.slider('Histogram bins', 3, 50, 10) if kind == 'Histogram' else 10
        top = st.slider('Maximum categories', 3, 30, 20) if kind == 'Bar chart' else 20
        fig = None
        try:
            fig = make_chart(view, kind, x, y, bins, top)
            st.pyplot(fig)
            image = png_bytes(fig)
            st.download_button('Save PNG', image, 'chart.png', 'image/png')
            notes = ('Association does not establish causation. Missing/non-finite numeric values are excluded. '
                     'Bar charts omit missing values and may show only the most frequent categories.')
            st.caption(notes)
            if st.button('Add chart to report'):
                add_item(ReportItem(f'{kind}: {x}' + (f' vs {y}' if y else ''),
                                    f'Chart of current filtered data. Bins={bins}; category limit={top}.',
                                    source, png=image, notes=notes,
                                    recipe={'type': 'chart', 'kind': kind, 'x': x, 'y': y, 'bins': bins,
                                            'top': top, 'filters': filters}))
        except DataValidationError as exc:
            st.warning(str(exc))
        finally:
            if fig is not None:
                plt.close(fig)

with tests_tab:
    st.subheader('Statistical analyses')
    for message in plugin_errors:
        st.warning(f'Plugin not loaded - {message}')
    method = st.selectbox('Analysis', list(METHODS) + list(plugin_map))
    if method in METHODS:
        mkind = METHODS[method]['kind']
        requirement = (f"Groups: {METHODS[method]['groups']}." if mkind == 'group' else
                       'Two numeric columns from the same rows.')
    else:
        mkind = plugin_map[method].kind
        requirement = f'Plugin: {plugin_map[method].description}'
    st.caption(requirement + ' Groups are determined after excluding invalid rows.')
    st.warning('Only run analyses when the study design and assumptions justify them. The app cannot establish '
               'independence, normality or equal variances automatically.')
    enough = (len(nums) >= 1 and len(df.columns) > 1) if mkind == 'group' else len(nums) >= 2
    if enough and not view.empty:
        if mkind == 'group':
            v1 = st.selectbox('Numeric measurement', nums, key='test_numeric_' + prefix)
            group_options = [c for c in df.columns if c != v1]
            want_two = method in ('Welch t-test', 'Mann-Whitney U')
            default_group = 0
            for i, c in enumerate(group_options):
                if c in cats and ((df[c].nunique() == 2) if want_two else (df[c].nunique() >= 3)):
                    default_group = i
                    break
            v2 = st.selectbox('Grouping variable', group_options, index=default_group,
                              key=f'test_group_{prefix}_{v1}_{method}')
            st.caption('Text/category groups are usually appropriate. Numeric category codes are allowed; '
                       'do not use continuous values as group labels.')
        else:
            first_label, second_label = (('Predictor (x)', 'Response (y)') if method == 'Linear regression'
                                         else ('First variable', 'Second variable'))
            v1 = st.selectbox(first_label, nums, key=f'test_a_{prefix}_{method}')
            v2 = st.selectbox(second_label, [c for c in nums if c != v1], key=f'test_b_{prefix}_{method}_{v1}')
        alpha = st.selectbox('Significance level alpha', [.01, .05, .10], index=1)
        signature = (context, method, v1, v2, alpha)
        if st.button('Run analysis'):
            state.pop('last_test', None)
            try:
                result = (run_test(view, v1, v2, method, alpha) if method in METHODS
                          else run_plugin(plugin_map[method], view, v1, v2, alpha))
                recipe = {'type': 'test', 'method': method, 'var1': v1, 'var2': v2, 'alpha': alpha,
                          'filters': filters}
                state.last_test = (signature, result, source, recipe)
            except DataValidationError as exc:
                problem(str(exc))
        saved = state.get('last_test')
        if saved and saved[0] == signature:
            result = saved[1]
            show_df(result.table)
            c1, c2 = st.columns(2)
            c1.metric(result.statistic_name, f'{result.statistic:.6g}')
            c2.metric('p-value', f'{result.pvalue:.6g}')
            if result.metrics:
                show_df(pd.DataFrame([{'Effect size / estimate': k, 'Value': v} for k, v in result.metrics.items()]))
            st.write(result.text)
            st.caption(f'Used: {result.used}; excluded: {result.excluded}. Group order follows first appearance '
                       'in the filtered data.')
            st.info(result.assumptions)
            if method in ('Welch t-test', 'One-way ANOVA'):
                with st.expander('Assumption diagnostics (informational)'):
                    try:
                        show_df(assumption_checks(view, v1, v2))
                        st.caption('Small samples have little power; large samples flag trivial deviations. '
                                   'Use these with plots and subject knowledge. They do not prove assumptions.')
                    except DataValidationError as exc:
                        st.info(str(exc))
            if st.button('Add analysis to report'):
                result_table = result.table.copy()
                if method not in ('Linear regression',):
                    result_table['Test statistic'] = result.statistic
                    result_table['p-value'] = result.pvalue
                extra = ''.join(f' {k}: {v:.6g}.' for k, v in result.metrics.items()
                                if isinstance(v, (int, float)))
                add_item(ReportItem(result.title, result.text, saved[2], result_table,
                                    notes=f'Used {result.used}; excluded {result.excluded}.{extra} '
                                          + result.assumptions, recipe=saved[3]))
    else:
        st.info('This analysis needs suitable columns and matching data.')

with report_tab:
    st.subheader(f'Report builder ({len(state.report_items)} items)')
    st.caption('Items are snapshots: changing filters does not edit existing report items. Each item records '
               'its own filters and selected row count. Cleaning or changing files clears the report.')
    for i, item in enumerate(state.report_items, 1):
        with st.expander(f'{i}. {item.title}'):
            st.write(item.text)
            st.caption(item.source)
            if item.table is not None:
                show_df(item.table)
            if item.png:
                st.image(item.png)
            if item.notes:
                st.caption(item.notes)
    if state.report_items:
        st.download_button('Export HTML report', memo('html', lambda: build_report(state.report_items, filename, len(df))),
                           'statistical_report.html', 'text/html')
        try:
            pdf = memo('pdf', lambda: build_pdf(state.report_items, filename, len(df)))
            st.download_button('Export PDF report', pdf, 'statistical_report.pdf', 'application/pdf')
        except Exception as exc:
            st.warning(f'PDF export is unavailable: {exc}')
        csv_name = filename if filename.lower().endswith('.csv') else 'data.csv'
        st.download_button('Download reproducible Python script',
                           memo('script', lambda: generate_script(csv_name, state.cleaning, state.report_items)),
                           'reproduce_analysis.py', 'text/x-python')
        st.download_button('Download original data file (for the script)', state.raw, csv_name, 'text/csv')
        st.caption('The script replays recorded cleaning steps and report analyses. Put it beside app.py, then run '
                   '"python reproduce_analysis.py your_file.csv".')
        if st.button('Remove last report item'):
            state.report_items.pop()
            bump()
            st.rerun()
        if st.button('Clear report'):
            state.report_items = []
            bump()
            st.rerun()
    else:
        st.info('Use Add to report in Describe, Charts or Tests, then export here.')
