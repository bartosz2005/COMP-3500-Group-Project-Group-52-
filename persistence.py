import base64
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from access import valid_name
from data_processing import CLEAN_OPERATIONS, DataValidationError
from reporting import ReportItem

FORMAT = 'datainsight-session'
VERSION = 1
MAX_SESSION_BYTES = 60 * 1024 * 1024
MAX_ITEMS = 200
MAX_PNG_BYTES = 5 * 1024 * 1024


def session_dir():
    return Path(os.environ.get('DATAINSIGHT_SESSION_DIR', Path(__file__).with_name('saved_sessions')))


@dataclass
class SessionData:
    filename: str
    raw: bytes
    cleaning: list
    report: list


def _json_default(value):
    if hasattr(value, 'item'):
        return value.item()
    return str(value)


def _table_to_dict(table):
    if table is None:
        return None
    frame = table.astype(object).where(table.notna(), None)
    return {'columns': [str(c) for c in table.columns], 'rows': frame.values.tolist()}


def _table_from_dict(data):
    if data is None:
        return None
    if not isinstance(data, dict) or not isinstance(data.get('columns'), list) or not isinstance(data.get('rows'), list):
        raise DataValidationError('Invalid table in session file.')
    return pd.DataFrame(data['rows'], columns=data['columns'])


def serialize_session(filename, raw, cleaning, report_items):
    payload = {'format': FORMAT, 'version': VERSION, 'filename': str(filename),
               'raw_b64': base64.b64encode(raw).decode('ascii'),
               'cleaning': [{'operation': c['operation'], 'columns': list(c['columns'])} for c in cleaning],
               'report': [{'title': i.title, 'text': i.text, 'source': i.source, 'notes': i.notes,
                           'table': _table_to_dict(i.table),
                           'png_b64': base64.b64encode(i.png).decode('ascii') if i.png else None,
                           'recipe': i.recipe} for i in report_items]}
    return json.dumps(payload, default=_json_default).encode('utf-8')


def deserialize_session(blob):
    if len(blob) > MAX_SESSION_BYTES:
        raise DataValidationError('Session file is too large.')
    try:
        data = json.loads(blob.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataValidationError('Session file is not valid JSON.') from exc
    if not isinstance(data, dict) or data.get('format') != FORMAT or data.get('version') != VERSION:
        raise DataValidationError('Unsupported session file.')
    try:
        raw = base64.b64decode(data['raw_b64'], validate=True)
        if not isinstance(data['filename'], str):
            raise TypeError('filename')
        cleaning = []
        for op in data['cleaning']:
            if op['operation'] not in CLEAN_OPERATIONS or not isinstance(op['columns'], list):
                raise ValueError('cleaning step')
            cleaning.append({'operation': op['operation'], 'columns': [str(c) for c in op['columns']]})
        if not isinstance(data['report'], list) or len(data['report']) > MAX_ITEMS:
            raise ValueError('report')
        items = []
        for entry in data['report']:
            png = base64.b64decode(entry['png_b64'], validate=True) if entry.get('png_b64') else None
            if png is not None and len(png) > MAX_PNG_BYTES:
                raise ValueError('image too large')
            recipe = entry.get('recipe')
            if recipe is not None and not isinstance(recipe, dict):
                raise ValueError('recipe')
            items.append(ReportItem(str(entry['title']), str(entry['text']), str(entry['source']),
                                    _table_from_dict(entry.get('table')), png, str(entry.get('notes', '')), recipe))
    except DataValidationError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise DataValidationError(f'Invalid session file ({exc}).') from exc
    return SessionData(data['filename'], raw, cleaning, items)


def _path(workspace, name):
    if not valid_name(workspace) or not valid_name(name):
        raise DataValidationError('Use 1-40 letters, digits, hyphens or underscores, starting with a letter or digit.')
    base = session_dir().resolve()
    path = (base / workspace / f'{name}.json').resolve()
    if base not in path.parents:
        raise DataValidationError('Invalid session location.')
    return path


def save_local(workspace, name, blob):
    path = _path(workspace, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(blob)
        os.replace(temp, path)
    except OSError as exc:
        if os.path.exists(temp):
            os.remove(temp)
        raise DataValidationError(f'Could not save the session: {exc}') from exc
    return path


def list_local(workspace):
    if not valid_name(workspace):
        return []
    folder = session_dir() / workspace
    return sorted(p.stem for p in folder.glob('*.json') if valid_name(p.stem)) if folder.is_dir() else []


def load_local(workspace, name):
    path = _path(workspace, name)
    if not path.is_file():
        raise DataValidationError('Saved session not found.')
    if path.stat().st_size > MAX_SESSION_BYTES:
        raise DataValidationError('Session file is too large.')
    return deserialize_session(path.read_bytes())
