"""Generate synthetic observations or train and evaluate covariance initializers."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parent
CODE = ROOT/'code/ai_damas_project_v2'
sys.path[:0] = [str(CODE/'scripts'), str(CODE/'src')]

def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def generate(output, seed, small=False):
    import numpy as np
    import torch
    import run_projective_parameterization_control as base
    protocol = json.loads((ROOT/'evidence/projective_optimizer_budget_protocol_v2.json').read_text())
    torch.set_num_threads(1)
    args = base.build_args(protocol, seed, 'cpu')
    grid, mic, points = base.engine.make_geometry(args)
    observations = {}
    records = []
    for stream in protocol['confirmatory_streams']:
        args.eval_seed_shift = stream['eval_seed_shift']
        args.eval_per_case = 1 if small else stream['eval_per_case']
        microphones, grid_t = base.geometry_for_stream(stream, args, grid, mic, points)
        batches = base.engine.fixed_eval_batches(args, grid, microphones, grid_t)
        for family, batch in batches.items():
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    array = value.detach().cpu().numpy()
                    name = f"{stream['geometry']}/{family}/{key}"
                    observations[name] = array
                    records.append(dict(name=name, shape=list(array.shape), dtype=str(array.dtype),
                                        sha256=hashlib.sha256(array.tobytes()).hexdigest()))
    np.savez_compressed(output/'observations.npz', **observations)
    write(output/'generation.json', dict(seed=seed, training_config=protocol['training_config'],
        streams=protocol['confirmatory_streams'], samples_per_family=1 if small else 16,
        arrays=records))
    print(f'Generated {len(records)} numerical arrays from both array geometries.', flush=True)

def train(output, seed, device, smoke=False):
    import torch
    import run_projective_parameterization_control as base
    protocol = json.loads((ROOT/'evidence/projective_optimizer_budget_protocol_v2.json').read_text())
    torch.set_num_threads(1)
    args = base.build_args(protocol, seed, device)
    if smoke:
        args.steps = 1
        args.batch_size = 1
    grid, mic, points = base.engine.make_geometry(args)
    trained, records = base.train_origins(args, grid, mic, points)
    states = {name: dict(prior=prior.state_dict(), head=head.state_dict(),
                        representation=rep, factor_adapter=adapter)
              for name, (prior, head, rep, adapter) in trained.items()}
    torch.save(dict(seed=seed, training_config=vars(args), origins=states), output/'initializers.pt')
    write(output/'training.json', dict(seed=seed, training_config=vars(args), records=records))
    print('Trained both initializer origins and saved their states.', flush=True)

def paired(output, seed, device, phase, optimizer):
    script = 'run_projective_optimizer_budget_control.py' if optimizer else 'run_projective_parameterization_control.py'
    protocol = 'projective_optimizer_budget_protocol_v2.json' if optimizer else 'projective_parameterization_control_protocol.json'
    command = [sys.executable, '-B', str(CODE/'scripts'/script), '--protocol', str(ROOT/'evidence'/protocol),
               '--phase', phase, '--seed', str(seed), '--out', str(output/'result.json'), '--device', device]
    if phase == 'confirm':
        lockflag = '--development-lock' if optimizer else '--tuning-lock'
        lockfile = 'projective_optimizer_budget_development_lock_v2.json' if optimizer else 'projective_parameterization_tuning_lock.json'
        command += [lockflag, str(ROOT/'evidence'/lockfile)]
    subprocess.run(command, cwd=CODE, check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['generate', 'train', 'smoke', 'same-s0', 'optimizer-budget'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--phase', choices=['tune','develop','confirm'], default='confirm')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.command in ('generate','smoke'):
        generate(output, args.seed, small=args.command=='smoke')
    if args.command in ('train','smoke'):
        train(output, args.seed, args.device, smoke=args.command=='smoke')
    if args.command in ('same-s0','optimizer-budget'):
        if args.command=='same-s0' and args.phase=='develop':
            parser.error('same-s0 uses --phase tune, not develop')
        if args.command=='optimizer-budget' and args.phase=='tune':
            parser.error('optimizer-budget uses --phase develop, not tune')
        paired(output,args.seed,args.device,args.phase,args.command=='optimizer-budget')

if __name__=='__main__':
    main()
