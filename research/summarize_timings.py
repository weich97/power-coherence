"""Recompute per-stage medians from recorded serial CPU repetitions."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent

def summarize():
    raw = ROOT/'timing/timings.jsonl'
    reference = json.loads((ROOT/'timing/result.json').read_text())
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == reference['raw_sha256']
    assert reference['status']=='complete'
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    config = json.loads((ROOT/'components/controls/config/synthetic_controls.json').read_text())['protocol']
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ('study','origin','representation','strategy'))].append(row)
    expected = set()
    for study in ('initialization','block_rates'):
        item=config['studies'][study]
        expected.update((study,origin,rep,strategy) for origin,rep,strategy in itertools.product(
            item['origins'],('legacy','power_coherence'),item['strategies']))
    expected.add(('lowrank','random','lowrank','scalar'))
    assert set(groups)==expected
    reference_groups={tuple(r[k] for k in ('study','origin','representation','strategy')):r for r in reference['summaries']}
    table = []
    expected_cells = set(itertools.product(('circular','spiral'),config['source_families'],range(3)))
    for identity, data in sorted(groups.items()):
        assert len(data)==36
        assert {(r['geometry'],r['family'],r['repetition']) for r in data}==expected_cells
        values={'whole_call_seconds':[r['whole_call_seconds'] for r in data]}
        if identity[0]!='lowrank':
            for r in data:
                ts=r['endpoint_seconds']
                assert set(ts)=={'0','20','80'}
                assert 0 <= ts['0'] <= ts['20'] <= ts['80'] <= r['whole_call_seconds']
            values.update({f'refinement_{n}_seconds':[r['endpoint_seconds'][str(n)] for r in data] for n in (0,20,80)})
            values.update({n:[r[n] for r in data] for n in ('initialization_seconds','conversion_seconds')})
        assert all(math.isfinite(v) and v>=0 for sequence in values.values() for v in sequence)
        medians={n:median(values[n]) for n in values}
        old=reference_groups[identity]
        assert old['n_batches']==len(data) and medians==old['medians']
        table.append(dict(zip(('study','origin','representation','strategy'),identity)) |
                     {'n_batches':36,'median_milliseconds':{n.removesuffix('_seconds'):1000*v for n,v in medians.items()}})
    return dict(rows=len(rows), batches_per_configuration=36, seed=reference['seed'],
                threads=reference['threads'], platform=reference['platform'],
                processor=reference['processor'], summaries=table)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=summarize()
    text=json.dumps(result,indent=2)+'\n'
    if args.output:
        with args.output.open('x',encoding='utf-8') as handle:handle.write(text)
    else:
        print(text,end='')
