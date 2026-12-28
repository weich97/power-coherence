"""Rebuild the manuscript tables from saved numerical results.

Python 3.12. Standard library only. No training, inference or network access.
Run: python -B render_tables.py --output /path/to/new_tables
Code license: MIT. See README.md for the scope of data permissions.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T7 = 2.3646242510102993


def mean(values):
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError('Expected nonempty finite numerical inputs')
    return statistics.mean(values)


def format_cell(cell):
    operation = cell['operation']
    digits = cell.get('digits', 3)
    signed = '+' if cell.get('signed', False) else ''
    def number(v):
        return format(v, f'{signed}.{digits}f')
    if operation == 'mean':
        return number(cell.get('scale', 1) * mean(cell['values']))
    if operation == 'value':
        return format(cell['value'], 'g')
    if operation == 'text':
        return cell['value']
    if operation == 'pair':
        return ' / '.join(number(cell.get('scale', 1) * mean(v)) for v in cell['values'])
    if operation in ('relative_reduction', 'difference_pp', 'relative_interval', 'positive_count'):
        left, right = cell['reference'], cell['candidate']
        if len(left) != len(right) or not left:
            raise ValueError('Unpaired numerical inputs')
        if operation == 'difference_pp':
            changes = [100 * (b - a) for a, b in zip(left, right)]
        else:
            if any(a <= 0 for a in left):
                raise ValueError('Relative reductions require positive reference values')
            changes = [100 * (a - b) / a for a, b in zip(left, right)]
        if operation == 'positive_count':
            return f'{sum(v > 0 for v in changes)}/{len(changes)}'
        value = mean(changes)
        if operation == 'relative_interval':
            if len(changes) != 8:
                raise ValueError('This interval uses eight paired seeds and seven degrees of freedom')
            half = T7 * statistics.stdev(changes) / math.sqrt(8)
            return f'{number(value)} [{number(value-half)}, {number(value+half)}]'
        return number(value)
    if operation == 'success_pairs':
        return ' / '.join(number(100 * item['successes'] / item['trials']) for item in cell['values'])
    raise ValueError(f'Unknown operation: {operation}')


def render_table(table):
    header = table['label_columns'] + table['metric_columns']
    rows = [row['labels'] + [format_cell(c) for c in row['cells']] for row in table['rows']]
    if any(len(row) != len(header) for row in rows):
        raise ValueError('Table column count differs')
    lines = [f"# Table {table['number']}: {table['title']}", '', table['description'], '',
             '| ' + ' | '.join(header) + ' |',
             '| ' + ' | '.join(['---'] * len(header)) + ' |']
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError('Choose a new output directory')
    data = json.loads((ROOT / 'table_data.json').read_text(encoding='utf8'))
    if [r['number'] for r in data['tables']] != list(range(1, 17)):
        raise ValueError('Expected Tables 1 through 16')
    destination.mkdir(parents=True)
    for table in data['tables']:
        (destination / f"table_{table['number']:02d}.md").write_text(render_table(table), encoding='utf8')
    print('Rebuilt all 16 tables from the accompanying numerical inputs.')


if __name__ == '__main__':
    main()
