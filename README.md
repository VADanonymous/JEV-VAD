# JEV-VAD

Code for **JEV-VAD: Efficient Semantic Endpointing via Early-Layer Representations of Audio Language Models**.

JEV-VAD predicts the probability that a speaker has finished their turn directly from audio. This release includes the full-depth model and two-stage SFT + RLCD training.

The model uses Qwen3-ASR-0.6B with question + criteria + audio input. The audio encoder, projector, and decoder weights are frozen; decoder LoRA and a scalar prediction head are trained. It has 787M total parameters and 4.59M trainable parameters.

## Installation

Use Python 3.12 and a CUDA GPU.

```bash
pip install -r requirements.txt
```

```bash
export JEV_CONFIG=/path/to/config.json
export JEV_RUN_DIR=/path/to/run
```

To load pretrained weights from disk, set `JEV_BASE_MODEL=/path/to/Qwen3-ASR-0.6B`.

## Training

Provide prepared 16 kHz audio and separate training and validation JSONL manifests. Each row contains:

```json
{"id":"example-id","source_id":"recording-id","audio_path":"audio/example.wav","label":1}
```

Labels are `0` for Continue and `1` for Stop. Keep examples from the same recording in one split. Set manifest paths and training options in your local configuration. Dataset preprocessing is not included.

```bash
python prepare.py
CUDA_VISIBLE_DEVICES=0 python train.py
```

Training runs SFT followed by RLCD. Rerun the command to resume. Checkpoints are saved to `$JEV_RUN_DIR/sft/latest.pt` and `$JEV_RUN_DIR/rlcd/latest.pt`.

## Inference

Score an audio file as a stream:

```bash
CUDA_VISIBLE_DEVICES=0 python stream.py "$JEV_RUN_DIR/rlcd/latest.pt" audio.wav
```

The script prints audio time and `p_stop` every 320 ms. Applications can use `Stream.push()`, `finish()`, and `reset()`.

Score a JSONL manifest:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py "$JEV_RUN_DIR/rlcd/latest.pt" samples.jsonl --output scores.npz
```

Each row needs `id`, `audio_path`, and `label`. Optional `start_sample` and `end_sample` specify audio bounds in 16 kHz samples. Audio paths are relative to the manifest. Output contains IDs, labels, logits, and Stop probabilities.
