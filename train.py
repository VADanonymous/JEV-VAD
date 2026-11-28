from common import *
from model import JEVVAD
from prepare import prepare
from rlcd import rlcd_loss
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup
import fcntl, traceback, gc
from events_evaluate import collate

def train_stage(stage, m, ds, order, protocol):
    out = H / stage
    out.mkdir(exist_ok=True)
    source = H / 'sft/latest.pt' if stage != 'sft' else None
    source_sha = sha(source) if source else None
    if (out / 'complete.json').exists():
        final = json.loads((out / 'complete.json').read_text())
        assert sha(out / 'latest.pt') == final['checkpoint_sha256']
        return
    if source:
        ck = torch.load(source, map_location='cpu', weights_only=False)
        assert ck['step'] == C['sft']['steps']
        m.load_weights(ck['model'])
        del ck
    init = fingerprint(m.weights())
    if source:
        expected = json.loads((H / 'sft/complete.json').read_text())['final_trainable_sha256']
        assert init == expected
    write(out / 'initialization_source.json', dict(source=str(source) if source else 'raw pretrained + fresh LoRA/random scalar head', source_sha256=source_sha, trainable_sha256=init, optimizer='fresh AdamW per stage; only own-stage resume restores optimizer', data_order_sha256=protocol['stage2_order_hash'] if source else protocol['order_hash']))
    params = [p for p in m.parameters() if p.requires_grad]
    cfg = C[stage]
    steps = cfg['steps']
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=C['weight_decay'])
    sched = get_cosine_schedule_with_warmup(opt, cfg['warmup'], steps)
    action_gen = torch.Generator(device='cuda').manual_seed(C['rlcd']['action_seed'])
    start = 0
    digest = sha(H / 'protocol.json')
    seed(C['second_stage_dropout_seed'] if source else C['seed'])
    if (out / 'latest.pt').exists():
        ck = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        assert ck['protocol_sha256'] == digest and ck['stage'] == stage and (ck['source_sha256'] == source_sha)
        m.load_weights(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        restore_rng(ck['rng'])
        action_gen.set_state(ck['action_rng'])
        start = ck['step']
        assert ck['next_example_offset'] == min(start * C['batch'], len(order))
        del ck
    m.train()
    assert not m.encoder.training
    beg = time.monotonic()
    status(phase='training', stage=stage, step=start, total=steps, resumed_from=start)
    for step in range(start + 1, steps + 1):
        ids = order[(step - 1) * C['batch']:step * C['batch']]
        assert ids
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        brier = 0.0
        bce = 0.0
        for j in range(0, len(ids), C['micro']):
            w, l, y = collate([ds[i] for i in ids[j:j + C['micro']]])
            z = m(w, l)
            target = y.to(device=z.device, dtype=z.dtype)
            loss = rlcd_loss(z, y, M=cfg['M'], epsilon=cfg['epsilon'], generator=action_gen) if stage == 'rlcd' else F.binary_cross_entropy_with_logits(z, target)
            assert torch.isfinite(loss), (stage, step)
            (loss * (len(y) / len(ids))).backward()
            total_loss += float(loss.detach()) * len(y) / len(ids)
            with torch.no_grad():
                brier += float((z.sigmoid() - target).square().mean()) * len(y) / len(ids)
                bce += float(F.binary_cross_entropy_with_logits(z, target)) * len(y) / len(ids)
        if step == 1:
            groups = {g: any((p.grad is not None and bool(p.grad.abs().sum() > 0) for n, p in m.named_parameters() if g in n)) for g in ['decoder.', 'event_head.']}
            assert all(groups.values())
            assert all((p.grad is None for p in m.parameters() if not p.requires_grad))
            write(out / 'first_gradient_check.json', dict(passed=True, groups=groups, frozen_parameters_no_grad=True, objective=cfg['objective'], micro=C['micro'], actual_examples=len(ids)))
        norm = torch.nn.utils.clip_grad_norm_(params, C['clip'])
        assert torch.isfinite(norm)
        used_lr = opt.param_groups[0]['lr']
        opt.step()
        sched.step()
        if step <= 3 or step % 10 == 0 or step == steps:
            rec = dict(stage=stage, step=step, total=steps, loss=total_loss, monitor_bce=bce, monitor_binary_brier=brier, grad_norm=float(norm), used_lr=used_lr, next_lr=sched.get_last_lr()[0], elapsed_s=time.monotonic() - beg, peak_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            with (out / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(rec) + '\n')
            status(phase='training', **rec)
        if step == 1 or step % C['checkpoint_every'] == 0 or step == steps:
            save(out / 'latest.pt', dict(model=m.weights(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), rng=rng_state(), action_rng=action_gen.get_state(), step=step, stage=stage, protocol_sha256=digest, source_sha256=source_sha, next_example_offset=min(step * C['batch'], len(order))))
    opt.zero_grad(set_to_none=True)
    write(out / 'complete.json', dict(stage=stage, step=steps, checkpoint_sha256=sha(out / 'latest.pt'), final_trainable_sha256=fingerprint(m.weights()), source_sha256=source_sha, protocol_sha256=digest))
    status(phase='stage_training_complete', stage=stage, step=steps)

def main():
    H.mkdir(parents=True, exist_ok=True)
    lock = (H / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    setup()
    ds, order, second, protocol = prepare()
    for stage in C['stage_order']:
        m = JEVVAD()
        train_stage(stage, m, ds, order if stage == 'sft' else second, protocol)
        del m
        gc.collect()
        torch.cuda.empty_cache()
if __name__ == '__main__':
    try:
        main()
    except Exception:
        status(phase='failed', error=traceback.format_exc())
        raise
