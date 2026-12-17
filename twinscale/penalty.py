"""A causal readout of recent token embeddings, with a learned residual on the copy logit."""

from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


def compress(embeddings):
    # The same parameter-free projection is used on training references and native CUDA steps.
    return F.normalize(embeddings.reshape(-1, 8, 128).float().sum(1), dim=-1)


class TokenPenalty(nn.Module):
    def __init__(self, length=32, width=32):
        super().__init__()
        self.length = length
        self.net = nn.Sequential(nn.Linear(length, width), nn.SiLU(), nn.Linear(width, 1))
        self.register_buffer("offset", torch.tensor(0.0))

    def forward(self, x):
        return self.net(x).flatten().float() - self.offset

    def penalty(self, x):
        return 32.0 * torch.tanh(F.relu(self(x)) / 3.0)

    def single(self, vec, history):
        current = compress(vec)
        sim = (history * current).sum(1)
        history.copy_(torch.cat((current, history[:-1]), dim=0))
        return self.penalty(sim.unsqueeze(0))


@contextmanager
def penalize_repeats(model, head):
    cache = []
    device = next(head.parameters()).device
    history = torch.zeros((head.length, 128), dtype=torch.float32, device=device)
    count = torch.zeros((), device=device, dtype=torch.long)

    def read(module, args, value):
        if args[0].shape == (1, 1):
            # Do not advance real state in the dry run that precedes CUDA graph recording.
            live = not value.is_cuda or torch.cuda.is_current_stream_capturing()
            penalty = head.single(value, history if live else torch.zeros_like(history))
            if live:
                count.add_((penalty[0] > 0).long())
            cache.append((args[0], penalty))

    def adjust(module, args, logits):
        if not cache:
            return logits
        token, penalty = cache.pop()
        if cache or logits.shape[:2] != (1, 1):
            raise RuntimeError("Unpaired copy score")
        index = token.unsqueeze(-1)
        raw = logits.gather(-1, index).float()
        return logits.scatter_(-1, index, (raw - penalty).to(logits.dtype))

    with model.model.language_model.embed_tokens.register_forward_hook(
        read
    ), model.lm_head.register_forward_hook(adjust):
        yield count
    if cache:
        raise RuntimeError("Unconsumed copy score")
