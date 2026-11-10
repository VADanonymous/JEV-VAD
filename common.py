from pathlib import Path
import os, sys, json, time, hashlib, random
import torch
import numpy as np
CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('SEMANTIC_TURN_ROOT', CODE.parent)).resolve()
H = CODE / 'runs'
H.mkdir(exist_ok=True)
C = json.loads((CODE / 'config.json').read_text())
Q = ROOT / 'qwen3asr-vad/Q13_originalprojector'
sys.path.insert(0, str(Q))
sys.path.insert(0, str(ROOT))
import support as S

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)

def sha(path):
    return S.sha(path)

def save(path, value):
    S.save(Path(path), value)

def status(**values):
    print(json.dumps(values), flush=True)

def setup():
    assert torch.cuda.is_available()
    assert not torch.distributed.is_initialized()
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    S.R.seed(C['seed'])

def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), python=random.getstate(), numpy=np.random.get_state())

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
