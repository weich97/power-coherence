"""Run only the registered extension, with explicit stage and failure records."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import feedback_gpu_common as c


def main(stage):
    p=c.load_protocol();root=c.PACKAGE/p['output_root']
    root.mkdir(parents=True,exist_ok=True)
    c.new_json(root/f'{stage}_dispatcher.json',dict(pid=os.getpid(),started=datetime.now(timezone.utc).isoformat(),
              protocol_sha256=c.sha(c.PROTOCOL),source_sha256=c.sha(__file__),stage=stage))
    logs=root/'logs';logs.mkdir(exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    def run(name,script,arguments):
        command=[sys.executable,'-u',str(c.ROOT/'scripts'/script),*arguments]
        with (logs/f'{name}.log').open('x') as log:
            process=subprocess.Popen(command,cwd=c.PACKAGE,env=env,stdout=log,stderr=subprocess.STDOUT)
            print(json.dumps(dict(start=name,pid=process.pid,command=command)),flush=True)
            code=process.wait()
            if code:raise RuntimeError(f'{name} failed with exit {code}')
        print(json.dumps(dict(completed=name)),flush=True)
    try:
        if stage=='development':
            def job(seed):
                run(f'development_{seed}','extend_feedback_training_rates.py',['train','--phase','development','--seed',str(seed)])
            with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(job,p['development_seeds']))
            run('selection','extend_feedback_training_rates.py',['select'])
            c.new_json(root/'development_complete.json',dict(complete=True,protocol_sha256=c.sha(c.PROTOCOL),
                       selection_sha256=c.sha(root/'training_selection.json')))
        else:
            if not (root/'development_complete.json').is_file():raise ValueError('Development is not complete')
            def job(seed):
                run(f'evaluation_{seed}','extend_feedback_training_rates.py',['train','--phase','evaluation','--seed',str(seed)])
            with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(job,p['evaluation_seeds']))
            pairs=[(s,d) for s in p['evaluation_seeds'] for d in p['evaluation']['datasets']]
            def endpoint(pair):
                seed,dataset=pair
                run(f'endpoints_{seed}_{dataset}','evaluate_feedback_gpu.py',['--seed',str(seed),'--dataset',dataset])
            with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(endpoint,pairs))
            c.new_json(root/'training_and_evaluation_complete.json',dict(complete=True,protocol_sha256=c.sha(c.PROTOCOL),sequential_timing_pending=True))
            run('timing_freeze','time_training_rate_extension.py',['--freeze'])
            run('timing','time_training_rate_extension.py',[])
            run('summary','summarize_feedback_gpu.py',['--root',str(root)])
            c.new_json(root/'all_gpu_work_complete.json',dict(complete=True,protocol_sha256=c.sha(c.PROTOCOL),
                       local_return_verified=False))
    except Exception as error:
        c.new_json(root/f'{stage}_failure.json',dict(error=repr(error),at=datetime.now(timezone.utc).isoformat()))
        raise


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['development','evaluation']);main(a.parse_args().stage)
