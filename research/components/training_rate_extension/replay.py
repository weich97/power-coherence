"""Replay the fixed experiment in a new directory without overwriting evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--destination', type=Path, required=True)
args = parser.parse_args()
destination = args.destination.resolve()
assert not destination.exists(), 'Choose a new replay directory'
manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
chosen = [entry for entry in manifest['files'] if (entry['path'].startswith(('code/', 'evidence/', 'results/feedback_gpu_v1/'))
          or entry['path'] == 'public_source_scope.json')
          and entry['path'] != 'evidence/feedback_training_rate_timing_v1.json']
for entry in chosen:
    assert hashlib.sha256((ROOT / entry['path']).read_bytes()).hexdigest() == entry['sha256']
destination.mkdir(parents=True)
for entry in chosen:
    target = destination / entry['path']
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / entry['path'], target)
env = dict(os.environ, PC_FOLLOWUP_PROTOCOL=str(destination / 'evidence/feedback_training_rate_extension_v1.json'),
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
scripts = destination / 'code/ai_damas_project_v2/scripts'
for name, phase in [('extend_feedback_training_rates.py', 'preflight'),
                    ('dispatch_training_rate_extension.py', 'development'),
                    ('dispatch_training_rate_extension.py', 'evaluation')]:
    subprocess.run([sys.executable, '-u', str(scripts / name), phase], cwd=destination, env=env, check=True)
print('Replay complete. Distributed evidence was not changed.')
