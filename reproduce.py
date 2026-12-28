"""Rebuild the eight experimental figures and sixteen tables from saved inputs.

Code license: MIT. See README.md for data permissions and reproduction scope.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose a new output directory')
    output.mkdir(parents=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               SOURCE_DATE_EPOCH='0')
    subprocess.run([sys.executable, '-B', str(ROOT/'render_tables.py'),
                    '--output', str(output/'tables')], env=env, cwd=ROOT, check=True)
    for number in range(2, 10):
        subprocess.run([sys.executable, '-B', str(ROOT/f'figure_{number}.py'),
                        '--output', str(output/f'figure_{number}.pdf')],
                       env=env, cwd=ROOT, check=True)
    print('Finished rebuilding Figures 2-9 and Tables 1-16.')


if __name__ == '__main__':
    main()
