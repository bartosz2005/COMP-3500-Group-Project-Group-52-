"""Generate a standalone Python script that replays recorded cleaning steps and report analyses."""
import json
import re

TEMPLATE = r"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from analysis import descriptive_statistics, frequency_table
from charts import make_chart, png_bytes
from data_processing import clean_data, filter_data, read_csv_bytes
from plugin_api import discover_plugins, run_plugin
from statistical_tests import METHODS, run_test

RECIPE = json.loads(__RECIPE__)


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else RECIPE["default_csv"])
    df = read_csv_bytes(path.read_bytes(), path.name)
    for op in RECIPE["cleaning"]:
        df = clean_data(df, op["operation"], op["columns"])
    out = Path("reproduced_output")
    out.mkdir(exist_ok=True)
    plugins = {p.name: p for p in discover_plugins()[0]}
    for number, step in enumerate(RECIPE["steps"], 1):
        view = filter_data(df, **step["filters"])
        kind = step["type"]
        stem = out / f"step{number:02d}_{kind}"
        print(f"Step {number}: {step['title']} ({len(view)} rows)")
        if kind == "describe":
            table = descriptive_statistics(view, step["columns"])
        elif kind == "frequency":
            table = frequency_table(view, step["column"])
        elif kind == "chart":
            fig = make_chart(view, step["kind"], step["x"], step.get("y"), step.get("bins", 10), step.get("top", 20))
            Path(str(stem) + ".png").write_bytes(png_bytes(fig))
            plt.close(fig)
            continue
        else:
            method = step["method"]
            if method in METHODS:
                result = run_test(view, step["var1"], step["var2"], method, step["alpha"])
            elif method in plugins:
                result = run_plugin(plugins[method], view, step["var1"], step["var2"], step["alpha"])
            else:
                raise SystemExit(f"Plugin not found: {method}")
            print(result.text)
            table = result.table
        table.to_csv(str(stem) + ".csv", index=False)
    print(f"Done. Output folder: {out.resolve()}")


if __name__ == "__main__":
    main()
"""


def _default(value):
    return value.item() if hasattr(value, 'item') else str(value)


def _safe_name(name):
    name = re.sub(r'[^A-Za-z0-9._-]', '_', str(name))
    return name if name.lower().endswith('.csv') else 'data.csv'


def generate_script(csv_name, cleaning, items):
    steps, skipped = [], 0
    for item in items:
        recipe = item.recipe
        if not recipe or recipe.get('type') not in ('describe', 'frequency', 'chart', 'test'):
            skipped += 1
            continue
        steps.append({**recipe, 'title': item.title})
    payload = {'default_csv': _safe_name(csv_name),
               'cleaning': [{'operation': c['operation'], 'columns': list(c['columns'])} for c in cleaning],
               'steps': steps}
    literal = repr(json.dumps(payload, default=_default))
    note = f'\n# Note: {skipped} report item(s) had no recorded recipe and were skipped.' if skipped else ''
    return (TEMPLATE.replace('__CSV_NAME__', payload['default_csv'])
            .replace('__NOTE__', note).replace('__RECIPE__', literal))
