"""Two speaker-conditioned adapters and a gated cross-layer acoustic skip."""

from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


def activity_masks(posterior):
    """Return silence/solo-by-ID/overlap and inactive/solo/overlap per speaker.

    Pass all recording slots on the original frame grid. Derive probabilities
    under the independent-activity approximation before any temporal pooling.
    """
    if (
        posterior.ndim != 2
        or posterior.size(1) > 8
        or not torch.isfinite(posterior).all()
        or torch.any((posterior < 0) | (posterior > 1))
    ):
        raise ValueError("Expected finite activity probabilities for up to eight speakers")
    p = posterior.float()
    slots = p.size(1)
    silence = (1 - p).prod(dim=-1, keepdim=True)
    self_slot = torch.eye(slots, device=p.device, dtype=torch.bool)
    others = p[:, None, :].expand(-1, slots, -1).masked_fill(self_slot, 0)
    solo = p * (1 - others).prod(dim=-1)
    overlap = (1 - silence - solo.sum(dim=-1, keepdim=True)).clamp_min(0)
    scene = torch.cat((silence, F.pad(solo, (0, 8 - slots)), overlap), dim=-1)
    speaker = torch.stack((1 - p, solo, p - solo), dim=-1)
    return scene, speaker


def frame_states(posterior, samples, tokens, stride=8):
    """Compute concurrency at 10 ms before pooling to the requested grid."""
    frames = (samples + 159) // 160
    if (
        posterior.ndim != 2
        or posterior.shape[1] != 8
        or not len(posterior)
        or abs(len(posterior) * 160 - samples) > 161
        or (frames + stride - 1) // stride != tokens
    ):
        raise ValueError("MOSS activity and acoustic token grids disagree")
    p = posterior[:frames]
    if len(p) < frames:
        p = torch.cat((p, p[-1:].expand(frames - len(p), -1)))
    scene, speaker = activity_masks(p)
    scene = torch.cat((scene[:, :1], scene[:, 1:9].sum(1, keepdim=True), scene[:, 9:]), dim=1)
    states = torch.cat((scene, speaker.flatten(1)), dim=1)
    pooled = F.avg_pool1d(states.T[None], stride, stride=stride, ceil_mode=True).squeeze(0).T
    if len(pooled) != tokens:
        raise ValueError("Incorrect MOSS conditioning length")
    return pooled[:, :3], pooled[:, 3:].reshape(tokens, 8, 3)


class TemporalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.local = nn.Conv1d(width, width, 5, padding=2, groups=width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        h = self.norm(x)
        local = self.local(h.T.unsqueeze(0)).squeeze(0).T
        return x + self.ff(h + local)


class MossSpeakerAdapter(nn.Module):
    """Compute eight modulated contributions before mixing them with the scene."""

    def __init__(self, blocks, radius, overlap_floor):
        super().__init__()
        rank, width = 384, 1024
        self.radius = radius
        self.overlap_floor = overlap_floor
        self.audio = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, rank))
        self.voice = nn.Linear(192, rank, bias=False)
        self.activity = nn.Linear(4, rank)
        self.film = nn.Linear(rank, 2 * rank)
        self.mix = nn.Linear(8 * rank + 3, 2 * rank)
        self.temporal = nn.Sequential(*(TemporalBlock(2 * rank) for _ in range(blocks)))
        self.out = nn.Linear(2 * rank, width, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, audio, scene, states, voices, confidence):
        t = audio.shape[1]
        if (
            audio.shape[0] != 1
            or scene.shape != (t, 3)
            or states.shape != (t, 8, 3)
            or voices.shape != (8, 192)
            or confidence.shape != (8,)
        ):
            raise ValueError("Expected synchronized conditioning for one recording")

        conf = confidence[None, :, None].expand(t, -1, -1)
        condition = self.activity(torch.cat((states, conf), dim=-1))
        voice = self.voice(voices)
        condition = condition + voice[None] * conf.to(condition.dtype)
        gain, shift = self.film(F.gelu(condition)).chunk(2, dim=-1)
        h = self.audio(audio.float())[0, :, None]
        contribution = F.gelu(h * (1 + gain.tanh()) + shift)

        activity = 1 - states[:, :, :1]
        contribution = contribution * activity.to(contribution.dtype)
        fused = self.mix(torch.cat((scene.to(contribution.dtype), contribution.flatten(1)), dim=-1))
        delta = self.out(F.gelu(self.temporal(fused)))[None]

        overlap = scene[None, :, 2:3]
        overlap = self.overlap_floor + (1 - self.overlap_floor) * overlap
        power = audio.float().square().mean(-1, keepdim=True)
        limit = self.radius * overlap * power.sqrt()
        magnitude = delta.float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        delta = delta.float() * (limit / (limit + magnitude).clamp_min(1e-6))
        return audio + delta.to(audio.dtype)


class Temporal(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.mix = nn.Sequential(
            nn.Linear(width, width * 2), nn.GLU(), nn.Dropout(dropout), nn.Linear(width, width)
        )

    def forward(self, x):
        z = self.conv(self.norm(x).transpose(0, 1)[None])[0].transpose(0, 1)
        return x + self.mix(z)


class AcousticSkip(nn.Module):
    """One gated skip between the 20 ms encoder and the 80 ms LM input."""

    def __init__(self, width=128, dropout=0.12, radius=0.055):
        super().__init__()
        self.radius = radius
        self.norm = nn.LayerNorm(1024, elementwise_affine=False)
        self.early = nn.Linear(1024, width)
        self.late = nn.Linear(1024, width)
        self.hint = nn.Linear(1024, width)
        self.presence = nn.Linear(3 + 8 * 3, width)
        self.voice = nn.Linear(192, width, bias=False)
        self.quality = nn.Linear(width * 3, width)
        self.stage = nn.Sequential(
            Temporal(width, 1, dropout),
            Temporal(width, 2, dropout),
            nn.LayerNorm(width),
            nn.Dropout(dropout),
        )
        self.residual = nn.Linear(width, 1024, bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, early, projected, base, scene, states, voices, confidence):
        h = self.early(self.norm(early.float()))
        y = self.late(self.norm(projected[0].float()))
        active = (1.0 - states[:, :, 0].float()) * confidence[None]
        spatial = self.presence(torch.cat([scene.float(), states.flatten(1).float()], 1))
        voice = (active @ self.voice(voices.float())) / active.sum(1, keepdim=True).clamp_min(1.0)
        prompt = self.hint(self.norm(base[0].float() - projected[0].float()))
        prior = spatial + voice + prompt
        mask = self.quality(torch.cat([h, y, prior], -1)).sigmoid()
        fused = y + mask * (h + prior)
        update = self.residual(self.stage(fused)).float()[None]
        # Bound the RMS residual per step, returning the original adapter exactly at initialization.
        rms = base.float().square().mean(2, keepdim=True).clamp_min(1.0e-10).sqrt()
        ratio = self.radius * rms
        size = update.square().mean(2, keepdim=True).clamp_min(1.0e-10).sqrt()
        delta = update * ratio / (ratio + size)
        return (base.float() + delta).to(base.dtype)


@contextmanager
def connect(engine, net):
    """Register before acoustic adaptation. The two hooks are removed together."""
    observed = []
    if engine.adapter is None or engine.acoustic_layer is None:
        raise ValueError("Missing speaker adapter or acoustic hook")

    def encoder(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        observed.append(h.flatten(0, 1))

    def adapter(module, args, output):
        if len(observed) != 1:
            raise RuntimeError("Missing or repeated encoder call")
        frames = output.shape[1]
        early = observed.pop()[: frames * 4].reshape(frames, 4, -1).float().mean(1).half()
        return net(early, args[0], output, *args[1:])

    with engine.acoustic_layer.register_forward_hook(encoder), engine.adapter.register_forward_hook(
        adapter
    ):
        yield
    if observed:
        raise RuntimeError("Unused encoder state")
