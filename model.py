"""JEV-VAD: pretrained audio tower/projector + decoder LoRA + scalar head."""
from common import C, BASE_MODEL, seed
import torch
from torch import nn

SEGMENTS = {
    'prefix': '<|im_start|>system\nYou are a voice activity detector.<|im_end|>\n<|im_start|>user\n',
    'qc': 'Has the user finished speaking? Answer 0 (continue) or 1 (stop).',
    'suffix': '<|im_end|>\n<|im_start|>assistant\n',
    'audio_start': '<|audio_start|>',
    'audio_end': '<|audio_end|>',
}

class AudioEncoder(nn.Module):
    def __init__(self, tower, extractor):
        super().__init__()
        self.model, self.extractor = tower, extractor
        self.requires_grad_(False)
        self.eval()

    def encode(self, wav, lens):
        seq = []
        device = next(self.model.parameters()).device
        for w, n in zip(wav, lens):
            f = self.extractor(w[:int(n)].detach().cpu().numpy(), sampling_rate=16000,
                               return_tensors='pt', return_attention_mask=True,
                               padding=True, truncation=False)
            length = f.attention_mask.sum(-1).to(device)
            seq.append(self.model(f.input_features.to(device)[0, :, :int(length[0])],
                                  feature_lens=length).last_hidden_state)
        lengths = torch.tensor([len(s) for s in seq], device=device)
        return nn.utils.rnn.pad_sequence(seq, batch_first=True), lengths

class JEVVAD(nn.Module):
    """One forward pass returns a Stop logit."""
    def __init__(self):
        super().__init__()
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
        from transformers import AutoProcessor
        from peft import LoraConfig, inject_adapter_in_model
        seed(C['seed'])
        full = Qwen3ASRForConditionalGeneration.from_pretrained(
            BASE_MODEL, attn_implementation='sdpa')
        processor = AutoProcessor.from_pretrained(BASE_MODEL)
        full.requires_grad_(False)
        self.encoder = AudioEncoder(full.thinker.audio_tower, processor.feature_extractor)
        self.decoder = full.thinker.model
        inject_adapter_in_model(LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']), self.decoder)
        self.hidden_size = full.thinker.config.text_config.hidden_size
        token_parts = {name: processor.tokenizer.encode(text, add_special_tokens=False)
                       for name, text in SEGMENTS.items()}
        for name in ['audio_start', 'audio_end']:
            assert len(token_parts[name]) == 1
            assert token_parts[name][0] != processor.tokenizer.unk_token_id
        for name, ids in token_parts.items():
            self.register_buffer(name + '_ids', torch.tensor(ids, dtype=torch.long), persistent=False)
        self.template_manifest = dict(segments=SEGMENTS, token_ids=token_parts,
                                     readout='last assistant-prefix token, before any answer')
        # The vocabulary output head is never retained or called.
        del full, processor
        self.cuda()
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(C['seed'] + 41)
            torch.cuda.manual_seed(C['seed'] + 41)
            self.event_head = nn.Linear(self.hidden_size, 1, device='cuda')
            nn.init.normal_(self.event_head.weight, std=0.02)
            nn.init.zeros_(self.event_head.bias)
        for name, p in self.named_parameters():
            assert p.requires_grad == ('lora_' in name or name.startswith('event_head.')), name
        assert self.hidden_size == 1024 and len(self.decoder.layers) == 28
        assert sum(p.numel() for n, p in self.named_parameters() if 'lora_' in n) == 4587520

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def serialize(self, audio, a_lens):
        embedding = self.decoder.get_input_embeddings()
        prefix, qc, suffix, begin, end = [embedding(getattr(self, name + '_ids'))
            for name in ['prefix', 'qc', 'suffix', 'audio_start', 'audio_end']]
        seqs = [torch.cat([prefix, qc, begin, audio[i, :int(n)].to(embedding.weight.dtype), end, suffix], 0)
                for i, n in enumerate(a_lens)]
        lengths = torch.tensor([len(s) for s in seqs], device=audio.device)
        inp = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        mask = (torch.arange(inp.shape[1], device=audio.device)[None] < lengths[:, None]).long()
        return inp, mask, lengths

    def decision_state(self, wav, lens):
        device = next(self.parameters()).device
        with torch.no_grad():
            audio, a_lens = self.encoder.encode(wav.to(device), lens.to(device))
        inp, mask, lengths = self.serialize(audio, a_lens)
        hidden = self.decoder(inputs_embeds=inp, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden[torch.arange(len(lengths), device=device), lengths - 1]

    def forward(self, wav, lens):
        return self.event_head(self.decision_state(wav, lens)).squeeze(-1)

    def weights(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters()
                if 'lora_' in n or n.startswith('event_head.')}

    def load_weights(self, state):
        actual = {n: p for n, p in self.named_parameters()
                  if 'lora_' in n or n.startswith('event_head.')}
        if set(actual) != set(state):
            raise ValueError('Checkpoint must contain precisely decoder LoRA and scalar head weights.')
        with torch.no_grad():
            for name, p in actual.items():
                if p.shape != state[name].shape:
                    raise ValueError('Checkpoint shape mismatch: ' + name)
                p.copy_(state[name])
