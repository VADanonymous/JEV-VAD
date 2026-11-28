"""Shared configuration and reproducible checkpoint utilities."""
from pathlib import Path
import os, json, time, hashlib, random
import torch
import numpy as np

CODE = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get('JEV_CONFIG', CODE / 'config.json')).resolve()
C = json.loads(CONFIG_PATH.read_text())
H = Path(os.environ.get('JEV_RUN_DIR', CODE / 'runs')).resolve()
BASE_MODEL = os.environ.get('JEV_BASE_MODEL', C['base_model'])

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)

def status(**values):
    print(json.dumps(values), flush=True)

def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)

def setup():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU training is not supported.')
    if torch.distributed.is_initialized():
        raise RuntimeError('This minimal entry point is single-GPU.')
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    seed(C['seed'])

def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                python=random.getstate(), numpy=np.random.get_state())

def restore_rng(state):
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])

def fingerprint(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
