"""Compute speaker embeddings in the separate torchaudio runtime."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from .audio import SR
from .artifacts import verify_voice

VOICE = dict(
    block_s=30,
    voice_frames=300,
    threshold=0.5,
    other_max=0.15,
    clean_min=0.8,
    min_frames=120,
    run_frames=20,
    batch=24,
)


def collect_bank(wave, posterior, model):
    _, totals, seconds = collect(wave, posterior, VOICE, model, model.device)
    return totals, seconds


def observations(wave, p, c):
    length = c["block_s"] * 100
    width = c["voice_frames"]
    count = (len(p) + length - 1) // length
    shape = count, p.shape[1]
    present = np.zeros(shape, bool)
    for j in range(count):
        block = p[j * length : (j + 1) * length]
        present[j] = np.any(block > c["threshold"], 0)

    def clips():
        for j in range(count):
            block = p[j * length : (j + 1) * length]
            unique = (block > c["other_max"]).sum(1) == 1
            for k in np.flatnonzero(present[j]):
                selected = unique & (block[:, k] >= c["clean_min"])
                edges = np.flatnonzero(np.diff(np.r_[0, selected.astype(int), 0])).reshape(-1, 2)
                spans = [
                    wave[(j * length + a) * 160 : (j * length + b) * 160]
                    for a, b in edges
                    if b - a >= c["run_frames"]
                ]
                if not spans:
                    continue
                clean = np.concatenate(spans)
                n = len(clean)
                samples = width * 160
                if n < c["min_frames"] * 160:
                    continue
                num = (n + samples - 1) // samples
                if n < samples:
                    clean = np.resize(clean, (samples, *clean.shape[1:]))
                for a in np.linspace(0, len(clean) - samples, num, dtype=int):
                    yield (j, k), n / SR / num, clean[a : a + samples]

    return present, clips()


def collect(wave, p, c, model, dev):
    present, examples = observations(wave, p, c)
    totals = np.zeros((*present.shape, 192), np.float32)
    duration = np.zeros(present.shape, np.float32)
    batch = []

    def apply():
        x = torch.from_numpy(np.stack([z[2] for z in batch])).to(dev)
        out = model(x).cpu().numpy()
        if out.shape != (len(batch), 192) or not np.isfinite(out).all():
            raise ValueError("Invalid voice embeddings")
        for (idx, w, _), v in zip(batch, out, strict=True):
            totals[idx] += v * w
            duration[idx] += w
        batch.clear()

    for item in examples:
        batch.append(item)
        if len(batch) == c["batch"]:
            apply()
    if batch:
        apply()
    if np.any((duration > 0) & ~present):
        raise ValueError("Evidence for an inactive speaker")
    return present, totals, duration


class Speaker(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device = "cuda:0"
        path = verify_voice()
        sys.path.insert(0, str(Path(".tools/redimnet2").resolve()))
        from redimnet2 import ReDimNet2Wrap

        state = torch.load(path, map_location="cpu", weights_only=True)
        self.net = ReDimNet2Wrap(**state["model_config"])
        self.net.load_state_dict(state["state_dict"], strict=True)
        self.eval().requires_grad_(False).to(self.device)

    @torch.no_grad()
    def forward(self, x):
        return F.normalize(self.net(x).flatten(1).float(), dim=1)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", type=Path)
    parser.add_argument("posterior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = Speaker()
    totals, seconds = collect_bank(
        np.load(args.wave, allow_pickle=False), np.load(args.posterior, allow_pickle=False), model
    )
    np.savez(args.output, totals=totals, seconds=seconds)
