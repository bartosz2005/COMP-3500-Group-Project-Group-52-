from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
from typing import Callable
import pandas as pd
from data_processing import DataValidationError
from statistical_tests import METHODS, TestResult

PLUGIN_DIR = Path(__file__).with_name('plugins')


@dataclass
class StatPlugin:
    name: str
    description: str
    kind: str
    run: Callable[[pd.DataFrame, str, str, float], TestResult]


def _as_list(value):
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def discover_plugins(directory=None):
    if os.environ.get('DATAINSIGHT_DISABLE_PLUGINS') == '1':
        return [], []
    folder = Path(directory) if directory is not None else PLUGIN_DIR
    plugins, errors, seen = [], [], set(METHODS)
    if not folder.is_dir():
        return plugins, errors
    for path in sorted(folder.glob('*.py')):
        if path.name.startswith('_'):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f'datainsight_plugin_{path.stem}', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if not hasattr(module, 'register'):
                raise ValueError('missing register() function')
            for plugin in _as_list(module.register()):
                if not isinstance(plugin, StatPlugin):
                    raise TypeError('register() must return StatPlugin objects')
                if plugin.kind not in ('group', 'paired'):
                    raise ValueError("plugin kind must be 'group' or 'paired'")
                if not plugin.name or plugin.name in seen:
                    raise ValueError(f'invalid or duplicate plugin name: {plugin.name!r}')
                seen.add(plugin.name)
                plugins.append(plugin)
        except Exception as exc:
            errors.append(f'{path.name}: {exc}')
    return plugins, errors


def run_plugin(plugin, df, var1, var2, alpha=0.05):
    try:
        result = plugin.run(df, var1, var2, alpha)
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(f'Plugin "{plugin.name}" failed: {exc}') from exc
    if not isinstance(result, TestResult):
        raise DataValidationError(f'Plugin "{plugin.name}" did not return a TestResult.')
    return result
