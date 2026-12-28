"""Verify all distributed evidence without training or changing result files."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
for entry in manifest['files']:
    path = ROOT / entry['path']
    assert path.stat().st_size == entry['bytes'], entry['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], entry['path']
os.environ['PC_FOLLOWUP_PROTOCOL'] = str(ROOT / 'evidence/feedback_training_rate_extension_v1.json')
sys.path.insert(0, str(ROOT / 'code/ai_damas_project_v2/scripts'))
import package_training_rate_extension as package
verification = package.verify_all()
assert verification == manifest['verification']
import summarize_feedback_gpu as summary
result = ROOT / 'results/feedback_training_rate_extension_v1'
original_writer = summary.c.new_json
checks = []
def compare(path, data):
    assert Path(path) == result / 'analysis.json'
    assert json.loads(json.dumps(data)) == json.loads(Path(path).read_text())
    checks.append(True)
summary.c.new_json = compare
try:
    summary.main(result)
finally:
    summary.c.new_json = original_writer
assert checks == [True]
print(json.dumps(dict(verification, files=len(manifest['files'])), indent=2))
