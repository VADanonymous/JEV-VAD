"""Direct NOUL readout; no vocabulary head, target token or EOS forward."""
from common import *
from torch import nn
from types import SimpleNamespace

class NoulModel(nn.Module):

    def __init__(self):
        super().__init__()
        S.R.seed(C['seed'])
        cfg = S.load_config(S.CONFIG)
        original = S.BackboneReplacement(cfg).cuda()
        self.encoder = original.encoder
        self.encoder.requires_grad_(False)
        self.decoder = original.llm.model
        self.prompt_text = original.prompt_text
        self.register_buffer('prompt_ids', original.prompt_ids.clone(), persistent=False)
        self.layout = 'qc_audio'
        body = cfg.llm.user_prompt
        assert self.prompt_text.count(body) == 1
        before, after = self.prompt_text.split(body)
        tokenizer = original.tok
        parts = {'prefix': before, 'qc': body, 'suffix': after, 'audio_start': '<|audio_start|>', 'audio_end': '<|audio_end|>'}
        token_parts = {n: tokenizer.encode(t, add_special_tokens=False) for n, t in parts.items()}
        assert token_parts['prefix'] + token_parts['qc'] + token_parts['suffix'] == self.prompt_ids.cpu().tolist(), 'Template split changed original q/c tokenization'
        for n in ['audio_start', 'audio_end']:
            assert len(token_parts[n]) == 1 and tokenizer.convert_tokens_to_ids(parts[n]) == token_parts[n][0]
            assert token_parts[n][0] != tokenizer.unk_token_id
        for n, ids in token_parts.items():
            self.register_buffer(n + '_ids', torch.tensor(ids, device='cuda', dtype=torch.long), persistent=False)
        self.template_manifest = dict(original_prompt=self.prompt_text, question='Has the user finished speaking?', criteria='Answer 0 (continue) or 1 (stop).', user_text=body, segments=parts, token_ids=token_parts, readout='last shared assistant-prefix token, before any answer', last_readout_token_id=token_parts['suffix'][-1], audio_marker_count=2, extra_learned_parameters=0)
        self.hidden_size = original.llm.config.hidden_size
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(C['seed'] + 41)
            torch.cuda.manual_seed(C['seed'] + 41)
            self.event_head = nn.Linear(self.hidden_size, 1, device='cuda', dtype=torch.float32)
            nn.init.normal_(self.event_head.weight, std=0.02)
            nn.init.zeros_(self.event_head.bias)
        del original
        for n, p in self.named_parameters():
            expected = 'lora_' in n or n.startswith('event_head.')
            assert p.requires_grad == expected, n
        assert self.hidden_size == 1024
        assert sum((p.numel() for n, p in self.named_parameters() if 'lora_' in n)) == 4587520
        assert sum((p.numel() for p in self.event_head.parameters())) == 1025

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def serialize(self, audio, a_lens, layout=None):
        embedding = self.decoder.get_input_embeddings()
        prefix, qc, suffix, begin, end = [embedding(getattr(self, name + '_ids')) for name in ['prefix', 'qc', 'suffix', 'audio_start', 'audio_end']]
        seqs = []
        for i, n in enumerate(a_lens):
            block = torch.cat([begin, audio[i, :int(n)].to(embedding.weight.dtype), end], 0)
            seqs.append(torch.cat([prefix, qc, block, suffix], 0))
        lens = torch.tensor([len(s) for s in seqs], device=audio.device)
        inp = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        mask = (torch.arange(inp.shape[1], device=audio.device)[None] < lens[:, None]).long()
        return (inp, mask, lens)

    def decision_state(self, wav, lens):
        dev = next(self.parameters()).device
        wav = wav.to(dev)
        lens = lens.to(dev)
        with torch.no_grad():
            audio, a_lens = self.encoder.encode(wav, lens)
        inp, mask, lengths = self.serialize(audio, a_lens)
        hidden = self.decoder(inputs_embeds=inp, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden[torch.arange(len(lengths), device=dev), lengths - 1]

    def forward(self, wav, lens):
        return self.event_head(self.decision_state(wav, lens)).squeeze(-1).float()

    def weights(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_weights(self, state):
        actual = {n: p for n, p in self.named_parameters() if p.requires_grad}
        assert set(actual) == set(state)
        with torch.no_grad():
            for n, p in actual.items():
                assert p.shape == state[n].shape
                p.copy_(state[n])

    def counts(self):
        return dict(total_unique_parameters=sum((p.numel() for p in self.parameters())), trainable_parameters=sum((p.numel() for p in self.parameters() if p.requires_grad)), event_head_parameters=1025, decoder_layers=len(self.decoder.layers), full_vocabulary_output_head_present=any(('lm_head' in n for n, _ in self.named_modules())), text_embedding_parameters=self.decoder.get_input_embeddings().weight.numel())
