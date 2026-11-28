"""Audio datasets: unpadded training windows; left-valid padded inference windows."""
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from common import C

def collate(batch):
    waves, labels = zip(*batch)
    lengths = torch.tensor([len(w) for w in waves], dtype=torch.long)
    out = torch.zeros(len(waves), int(lengths.max()))
    for i, w in enumerate(waves):
        out[i, :len(w)] = w
    return out, lengths, torch.tensor(labels, dtype=torch.long)

class TrainingAudio(torch.utils.data.Dataset):
    def __init__(self, rows, audio_root):
        self.rows, self.audio_root = rows, Path(audio_root)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = self.audio_root / row['audio_path']
        a, sr = sf.read(path, always_2d=True)
        if sr != 16000:
            raise ValueError('Training audio must be 16kHz: ' + str(path))
        a = a.mean(1)
        if not 0 < len(a) <= C['window_samples']:
            raise ValueError('Prepared audio has an invalid length: ' + str(path))
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.get_default_dtype()), row['label']

class Audio(torch.utils.data.Dataset):
    def __init__(self, rows, audio_root='.'):
        self.rows, self.audio_root = rows, Path(audio_root)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = row.get('audio_path', row.get('wav'))
        if path is None:
            raise ValueError('Prediction rows need audio_path (or wav).')
        with sf.SoundFile(self.audio_root / path) as f:
            if f.samplerate != 16000:
                raise ValueError('Inference audio must be 16kHz.')
            end = int(row.get('end_sample', len(f)))
            start_bound = int(row.get('start_sample', 0))
            if not 0 <= start_bound <= end <= len(f):
                raise ValueError('Invalid causal audio bounds.')
            start = max(start_bound, end - C['window_samples'])
            f.seek(start)
            a = f.read(end - start, always_2d=True).mean(1)
        return torch.as_tensor(np.pad(a, (C['window_samples'] - len(a), 0)), dtype=torch.get_default_dtype()), row.get('label', 0)
