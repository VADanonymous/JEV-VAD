from common import *
import soundfile as sf

class Audio(torch.utils.data.Dataset):

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with sf.SoundFile(r['wav']) as f:
            assert f.samplerate == 16000
            end = min(len(f), int(r.get('end_sample', len(f))))
            start = max(int(r.get('start_sample', 0)), end - C['window_samples'])
            f.seek(start)
            a = f.read(end - start, dtype='float32', always_2d=True).mean(1)
        assert len(a) <= C['window_samples']
        return (torch.from_numpy(np.pad(a, (C['window_samples'] - len(a), 0))), r['label'])
