# JEV

End-of-turn detection with a binary readout head and two-stage training: SFT, then RLCD. Input order is question → criteria → audio.

`noul.py` defines the model, `rlcd.py` implements the loss, and `train.py` runs both stages. Settings are in `config.json`.

Run inside the original semantic_turn_detection environment, with its Q13 model, shared modules and training data available:

```bash
export SEMANTIC_TURN_ROOT=/path/to/semantic_turn_detection
CUDA_VISIBLE_DEVICES=0 python train.py
```

For checkpoint predictions (16 kHz audio paths in the manifest):

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py runs/rlcd/latest.pt /path/to/manifest.jsonl --output scores.npz
```

Inference uses the latest 2.56 seconds, left padding and FP32 sigmoid after BF16 forward. This saves predictions only; benchmark metrics are not included.

Checkpoints are written to `runs/`. This is a trimmed code snapshot, not a standalone package. Data, weights, logs and comparison experiments are omitted. The source experiment is `JEVmethod/J1_order_ablation/qc_audio/rlcd`; the original files are unchanged.
