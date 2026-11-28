"""Causal 320ms scoring of a trailing 5.12s window (no encoder/KV cache)."""
import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from common import C, setup
from model import JEVVAD

class Stream:
    """One independent audio buffer per stream; model weights may be shared."""
    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.audio = np.empty(0)
        self.pending = np.empty(0)
        self.samples = 0

    @torch.inference_mode()
    def _step(self, packet):
        self.audio = np.concatenate([self.audio, packet])[-C['window_samples']:]
        self.samples += len(packet)
        window = np.pad(self.audio, (C['window_samples'] - len(self.audio), 0))
        logit = self.model(torch.as_tensor(window, dtype=torch.get_default_dtype())[None], torch.tensor([len(window)]))
        return dict(audio_time_s=self.samples / 16000, p_stop=float(logit.sigmoid().item()))

    def push(self, packet):
        packet = np.asarray(packet)
        if packet.ndim != 1 or not np.isfinite(packet).all():
            raise ValueError('Input must be finite mono 16kHz samples.')
        self.pending = np.concatenate([self.pending, packet])
        out = []
        stride = C['stride_samples']
        while len(self.pending) >= stride:
            out.append(self._step(self.pending[:stride]))
            self.pending = self.pending[stride:]
        return out

    def finish(self):
        out = [self._step(self.pending)] if len(self.pending) else []
        self.pending = np.empty(0)
        return out

if __name__ == '__main__':
    import json
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint', type=Path)
    p.add_argument('audio', type=Path)
    args = p.parse_args()
    setup()
    model = JEVVAD()
    model.load_weights(torch.load(args.checkpoint, map_location='cpu', weights_only=False)['model'])
    model.requires_grad_(False).eval()
    state = Stream(model)
    with sf.SoundFile(args.audio) as f:
        if f.samplerate != 16000 or f.channels != 1:
            raise ValueError('Expected mono 16kHz audio.')
        for block in f.blocks(blocksize=C['stride_samples']):
            for result in state.push(block):
                print(json.dumps(result), flush=True)
    for result in state.finish():
        print(json.dumps(result), flush=True)
