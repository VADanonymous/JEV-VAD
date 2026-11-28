"""Validate externally prepared training examples and construct stage orders."""
from common import *
from events_evaluate import TrainingAudio

def read_manifest(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty manifest: ' + str(path))
    ids = [row['id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Example IDs must be unique: ' + str(path))
    for row in rows:
        if row['label'] not in (0, 1):
            raise ValueError('Labels must be 0 or 1.')
        if not row.get('source_id') or not row.get('audio_path'):
            raise ValueError('Examples require source_id and audio_path.')
    return rows

def stage_order(count, steps):
    generator = torch.Generator().manual_seed(C['seed'])
    order = []
    required = steps * C['batch']
    while len(order) < required:
        order.extend(torch.randperm(count, generator=generator).tolist())
    return order[:required]

def prepare():
    manifest = (CONFIG_PATH.parent / C['train_manifest']).resolve()
    val_manifest = (CONFIG_PATH.parent / C['val_manifest']).resolve()
    rows, val = read_manifest(manifest), read_manifest(val_manifest)
    if {r['source_id'] for r in rows} & {r['source_id'] for r in val}:
        raise ValueError('Train/validation source overlap')
    order = stage_order(len(rows), C['sft']['steps'])
    second = stage_order(len(rows), C['rlcd']['steps'])
    digest = lambda x: hashlib.sha256(json.dumps(x).encode()).hexdigest()
    protocol = dict(config=C, layout='qc_audio', order_hash=digest(order),
                    stage2_order_hash=digest(second),
                    train_manifest=sha(manifest), val_manifest=sha(val_manifest),
                    base_model=BASE_MODEL,
                    code_sha256={p.name: sha(p) for p in sorted(CODE.glob('*.py'))})
    H.mkdir(parents=True, exist_ok=True)
    path = H / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Run configuration/data/code changed'
    else:
        write(path, protocol)
    audio_root = (CONFIG_PATH.parent / C['audio_root']).resolve()
    return TrainingAudio(rows, audio_root), order, second, protocol

if __name__ == '__main__':
    ds, order, second, protocol = prepare()
    print(json.dumps(dict(train_examples=len(ds), sft_updates=C['sft']['steps'],
                         rlcd_updates=C['rlcd']['steps']), indent=2))
