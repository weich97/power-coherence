"""Bounded process queue. Stops at failures and never overwrites partial runs."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone
import feedback_gpu_common as c


def main():
    p=c.load_protocol()
    if p['status']!='frozen_before_development':
        raise ValueError('Protocol not frozen')
    root=c.PACKAGE/p['output_root']
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'dispatcher.lock'
    c.new_json(lock,dict(pid=os.getpid(),started=datetime.now(timezone.utc).isoformat(),protocol_sha256=c.sha(c.PROTOCOL)))
    logs=root/'logs'
    logs.mkdir(exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    def run(name,script,arguments,finished):
        if finished.is_file():
            data=json.loads(finished.read_text())
            if data.get('protocol_sha256')!=c.sha(c.PROTOCOL):raise ValueError('Mismatched existing result')
            return
        command=[sys.executable,'-u',str(c.ROOT/'scripts'/script),*arguments]
        print(json.dumps(dict(start=name,command=command)),flush=True)
        with (logs/f'{name}.log').open('x') as log:
            subprocess.run(command,env=env,cwd=c.PACKAGE,stdout=log,stderr=subprocess.STDOUT,check=True)
        if not finished.is_file():raise RuntimeError('Missing completion result')
        print(json.dumps(dict(complete=name)),flush=True)
    def train(seed,phase):
        run(f'{phase}_{seed}','run_feedback_gpu.py',['--phase',phase,'--seed',str(seed)],
            root/phase/f'seed_{seed}'/'result.json')
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda seed:train(seed,'development'),p['development_seeds']))
        run('selection','run_feedback_gpu.py',['--phase','select'],root/'training_selection.json')
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda seed:train(seed,'evaluation'),p['evaluation_seeds']))
        jobs=[(seed,dataset) for seed in p['evaluation_seeds'] for dataset in p['evaluation']['datasets']]
        def evaluate(job):
            seed,dataset=job
            run(f'endpoints_{seed}_{dataset}','evaluate_feedback_gpu.py',['--seed',str(seed),'--dataset',dataset],
                root/'endpoints'/f'seed_{seed}'/dataset/'result.json')
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(evaluate,jobs))
        c.new_json(root/'training_and_evaluation_complete.json',dict(complete=True,
                   protocol_sha256=c.sha(c.PROTOCOL),sequential_timing_pending=True))
    except Exception as error:
        c.new_json(root/'dispatcher_failure.json',dict(error=repr(error),at=datetime.now(timezone.utc).isoformat()))
        raise


if __name__=='__main__':
    main()
