from common import *
import math

def prepare():
    reference = json.loads(S.OLD_PROTOCOL.read_text())
    assert C['window_samples'] == 40960
    assert C['window_samples'] % 10240 == 0
    assert sha(S.TRAIN / 'manifest.jsonl') == reference['train_manifest']
    assert sha(S.VAL / 'manifest.jsonl') == reference['val_manifest']
    ds = S.WindowDataset(S.TRAIN / 'manifest.jsonl', S.TRAIN, S.WindowConfig(256, 32), continue_keep_prob=C['continue_keep_prob'], seed=C['seed'])
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(C['seed'])).tolist()
    order = order[:len(order) // 4 * 4]
    assert hashlib.sha256(json.dumps(ds.examples).encode()).hexdigest() == reference['sampling_hash']
    assert hashlib.sha256(json.dumps(order).encode()).hexdigest() == reference['order_hash']
    assert ds.label_counts() == reference['label_counts']
    assert math.ceil(len(order) / C['batch']) == C['sft']['steps']
    assert not {u.id for u in ds.utts} & {json.loads(s)['id'] for s in (S.VAL / 'manifest.jsonl').open()}
    second = order[:C['rlcd']['steps'] * C['batch']]
    assert len(second) == C['rlcd']['steps'] * C['batch']
    protocol = dict(config=C, layout='qc_audio', order_hash=reference['order_hash'], stage2_order_hash=hashlib.sha256(json.dumps(second).encode()).hexdigest(), train_manifest=reference['train_manifest'], val_manifest=reference['val_manifest'], code_sha256={p.name: sha(p) for p in CODE.glob('*.py')})
    path = H / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Run configuration changed'
    else:
        write(path, protocol)
    return (ds, order, second, protocol)
