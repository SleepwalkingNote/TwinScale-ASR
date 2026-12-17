"""Speaker activity, frame alignment and shared conditioning for one recording."""

from pathlib import Path
import numpy as np
import torch
from .audio import SR
from .adapters import frame_states
from .artifacts import verify_model


class NeuralDiarizer:
    def __init__(self, device):
        from transformers import AutoProcessor, AutoModelForAudioFrameClassification

        root = Path("weights/nemotron")
        info = verify_model("nemotron")
        self.device = device
        self.proc = AutoProcessor.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        self.net = (
            AutoModelForAudioFrameClassification.from_pretrained(
                root,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float32,
            )
            .to(device)
            .eval()
        )
        fe = self.proc.feature_extractor
        if (
            fe.sampling_rate != SR
            or fe.hop_length != 160
            or self.net.config.head_config.num_speakers != 8
        ):
            raise ValueError("Unexpected frame dimensions")
        self.revision = info["sha"]

    @torch.inference_mode()
    def __call__(self, wave):
        # Offline mode runs a bounded FIFO and arrival-order cache inside the official implementation.
        args = self.proc(wave, sampling_rate=SR, return_tensors="pt").to(self.device)
        logits = self.net(**args).logits
        n = int(args["attention_mask"][0].sum())
        if tuple(logits.shape) != (1, args["attention_mask"].size(1), 8):
            raise ValueError("Misaligned network output")
        p = logits[0, :n].sigmoid().float().cpu().numpy()
        if abs(len(wave) - n * 160) > 161:
            raise ValueError(f"Coverage mismatch: {n} frames for {len(wave)} samples")
        return p


def condition(bank, samples, lengths, device, stride=8):
    p, totals, seconds = bank
    p = p[: (samples + 159) // 160]
    step = 160 * stride
    tokens = int(lengths.sum()) if lengths is not None else (samples + step - 1) // step
    scene, states = frame_states(torch.from_numpy(p), samples, tokens, stride=stride)
    total = totals.sum(axis=0)
    clean = seconds.sum(axis=0)
    norm = np.linalg.norm(total, axis=1)
    voices = total / np.maximum(norm[:, None], 1e-6)
    confidence = np.minimum(norm / np.maximum(clean, 3.0), 1.0)
    return tuple(
        x.to(device)
        for x in (scene, states, torch.from_numpy(voices), torch.from_numpy(confidence))
    )


def acoustic_hook(layer, adapter, features, calls):
    """Adapt valid 20 ms frames in the native concatenated 30-second chunks."""
    tokens = len(features[0])

    def apply(_module, _inputs, output):
        calls.append(1)
        h = output[0] if isinstance(output, tuple) else output
        if h.ndim != 3 or not h.shape[1] * (h.shape[0] - 1) < tokens <= h.shape[0] * h.shape[1]:
            raise ValueError("MOSS acoustic layer frames disagree with the native chunk grid")
        flat = h.reshape(-1, h.shape[-1])
        updated = adapter(flat[None, :tokens], *features)[0]
        h = torch.cat((updated, flat[tokens:]), dim=0).reshape_as(h)
        return (h, *output[1:]) if isinstance(output, tuple) else h

    return layer.register_forward_hook(apply)
