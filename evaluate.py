"""Save checkpoint predictions for a local EOT manifest."""
import argparse
from common import *
from events_evaluate import Audio
from noul import NoulModel


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, default=Path('scores.npz'))
    args = parser.parse_args()
    setup()
    model = NoulModel()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_weights(checkpoint['model'])
    model.requires_grad_(False).eval()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    loader = torch.utils.data.DataLoader(
        Audio(rows), batch_size=C['evaluation_batch'], collate_fn=S.collate,
        num_workers=0, generator=torch.Generator().manual_seed(777),
    )
    logits, labels = [], []
    for wav, lengths, target in loader:
        assert bool((lengths == C['window_samples']).all())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores = model(wav, lengths).float()
        logits.extend(scores.cpu().tolist())
        labels.extend(target.tolist())
    assert labels == [row['label'] for row in rows]
    assert np.isfinite(logits).all()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, ids=np.array([row['id'] for row in rows]),
        labels=np.array(labels), logits=np.array(logits),
        probs=torch.tensor(logits, dtype=torch.float32).sigmoid().numpy(),
    )


if __name__ == '__main__':
    main()
