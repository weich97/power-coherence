"""Shared implementation for separately registered original-feedback controls."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import run_power_coherence_smoke as engine
from aero_loc_ml.power_coherence import normalize_nonnegative_power
from aero_loc_ml.refiner_aware import map_shape_loss, best_scaled_relative_error
from aero_loc_ml.pat_refinement_controls import map_metrics
from aero_loc_ml.projective_covariance_control import covariance_diagonal_map, matched_initial_coordinates, trace_normalized_covariance

PROTOCOL = Path(os.environ.get('PC_FOLLOWUP_PROTOCOL', str(PACKAGE / 'evidence/feedback_gpu_protocol_v1.json')))
KINDS = ('legacy', 'power_coherence', 'damas_fista')
DOMAINS = ('analytic', 'finite_snapshot')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')

def load_protocol():
    p = json.loads(PROTOCOL.read_text(encoding='utf8'))
    scope = json.loads((PACKAGE / 'public_source_scope.json').read_text(encoding='utf8'))
    if scope['schema_version'] != 1:
        raise ValueError('Unsupported public source scope')
    protocol_path = PROTOCOL.resolve().relative_to(PACKAGE.resolve()).as_posix()
    if sha(PROTOCOL) != scope['protocols'].get(protocol_path):
        raise ValueError('Changed frozen protocol: ' + protocol_path)
    omitted = scope['omitted_sources']
    helper = scope['validation_helper']
    bound = {item['path']: item['sha256'] for item in p['bindings']}
    if len(bound) != len(p['bindings']) or not set(omitted).issubset(bound):
        raise ValueError('Invalid public source bindings')
    if bound.get(helper['path']) != helper['original_sha256']:
        raise ValueError('Changed original validation-helper binding')
    if sha(PACKAGE / helper['path']) != helper['public_sha256']:
        raise ValueError('Changed public validation helper')
    for item in p['bindings']:
        if item['path'] in omitted:
            omitted_path = PACKAGE / item['path']
            if item['sha256'] != omitted[item['path']] or omitted_path.exists() or omitted_path.is_symlink():
                raise ValueError('Changed omitted-source binding: ' + item['path'])
            continue
        if item['path'] == helper['path']:
            continue
        if sha(PACKAGE / item['path']) != item['sha256']:
            raise ValueError('Changed frozen source: '+item['path'])
    return p

def args_for(p, seed, device):
    return SimpleNamespace(**p['training_config'], seed=seed, device=device,
                           train_seed_shift=p['streams']['training'], anchor_weight=0.05)

def tensor_digest(*values):
    h = hashlib.sha256()
    for value in values:
        a = value.detach().cpu().contiguous()
        h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
        h.update(a.numpy().tobytes())
    return h.hexdigest()

def setup(device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')

def upstream_class():
    file = ROOT / 'third_party/damas_fista_net/upstream.py'
    if sha(file) != 'bb5bb4bf0dc02132e30b3333ac484788444f4f6dc565166cdf9a316ec6d92b33':
        raise ValueError('Upstream implementation changed')
    spec = importlib.util.spec_from_file_location('damas_fista_upstream', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DAMAS_FISTA_Net

def make_model(kind, args, grid, seed):
    # Matched initial weights across observation domains and rate candidates.
    torch.manual_seed(seed)
    if kind == 'damas_fista':
        model = upstream_class()(5)
        model.linear = torch.nn.Linear(len(grid.points), len(grid.points))
        return model.to(args.device)
    prior, head = engine.make_models(args, grid)
    return torch.nn.ModuleDict({'prior': prior, 'head': head})

def basic_batch(args, grid, mic, points, rng, size):
    batch = engine.benchmark.make_batch(engine.benchmark.CASES, grid, mic, points,
        engine.data_args(args), rng, size, augment=False)
    # Dense truth covariance and PSFs are not retained in GPU training batches.
    return {k: batch[k] for k in ('Cs','Hs','target_power','frequency_norm','frequency_hz')}

def features(batch, device, snapshots=0, generator=None):
    b = {k: batch[k].to(device) for k in ('Cs','Hs','target_power','frequency_norm','frequency_hz')}
    C = b['Cs']
    C = C / torch.diagonal(C, dim1=-2, dim2=-1).real.sum(-1)[:, None, None]
    if snapshots:
        root = torch.linalg.cholesky(C.to(torch.complex128))
        shape = (len(C), C.shape[-1], snapshots)
        zr = torch.randn(shape, generator=generator, device=device, dtype=torch.float64)
        zi = torch.randn(shape, generator=generator, device=device, dtype=torch.float64)
        x = root @ torch.complex(zr, zi) / np.sqrt(2.)
        C = (x @ x.mH / snapshots).to(torch.complex64)
        C = C / torch.diagonal(C, dim1=-2, dim2=-1).real.sum(-1)[:, None, None]
    H = b['Hs']
    raw = (H.conj() * (C @ H)).sum(-2).real
    off = C - torch.diag_embed(torch.diagonal(C, dim1=-2, dim2=-1))
    dr = (H.conj() * (off @ H)).sum(-2).real
    b.update(Cs=C, bf=normalize_nonnegative_power(raw), bf_dr=normalize_nonnegative_power(dr))
    return b

def fista_inputs(batch):
    H = batch['Hs'].to(torch.complex128)
    C = batch['Cs'].to(torch.complex128)
    gram = H.mH @ H
    A = gram.abs().square()
    ATA = A.transpose(-2,-1) @ A
    L = torch.linalg.eigvalsh(ATA)[..., -1].clamp_min(1e-12)[:, None, None]
    return C, H.shape[-2]*H, A, ATA, L

def output(model, kind, batch, inputs=None):
    if kind == 'damas_fista':
        raw = model(*(fista_inputs(batch) if inputs is None else inputs)).squeeze(-1)
        return raw, None, None
    adapter = 'power_gated_initial' if kind == 'legacy' else 'raw_initial'
    power, factor = engine.initializer_outputs(model['prior'], model['head'], batch, adapter)
    raw = engine.representation_power_map(power, factor, kind)
    predicted = engine.representation_csm(batch['Hs'], power, factor, kind)
    return raw, predicted, (power, factor)

def loss_for(model, kind, batch, inputs=None):
    raw, predicted, _ = output(model, kind, batch, inputs)
    if kind == 'damas_fista':
        target = normalize_nonnegative_power(batch['target_power']).to(raw.dtype)
        return (raw-target).square().sum()
    return map_shape_loss(raw, batch['target_power']) + 0.8*best_scaled_relative_error(batch['Cs'], predicted)

def metrics_for(raw, batch):
    return {k: v.detach().cpu().tolist() for k,v in map_metrics(raw, batch['target_power']).items()}

def diagonal_csm(raw, H):
    p = normalize_nonnegative_power(raw).to(H.dtype)
    return (H*p[:,None,:]) @ H.mH

def save_models(path, models, metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    states = {k:{n:v.detach().cpu() for n,v in model.state_dict().items()} for k,model in models.items()}
    torch.save({'models': states, 'metadata': metadata}, path)
