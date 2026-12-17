"""TwinScale-ASR Direct. One CUDA-graph generation per recording."""

from contextlib import ExitStack
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
from safetensors.torch import load_file
import soundfile as sf
import torch

from .adapters import AcousticSkip, MossSpeakerAdapter, connect
from .artifacts import ADAPTER_SHA, verify_adapter, verify_model
from .audio import audio, parse, record, PROMPT, SR
from .conditioning import NeuralDiarizer, acoustic_hook, condition
from .penalty import TokenPenalty, penalize_repeats


def load_components(path, device):
    """Require every parameter to belong to one of the four inference components."""
    weights = load_file(str(path), device="cpu")
    components = {
        "early": MossSpeakerAdapter(3, 0.075, 0.15),
        "late": MossSpeakerAdapter(4, 0.05, 0.20),
        "skip": AcousticSkip(),
        "text": TokenPenalty(),
    }
    for name, module in components.items():
        state = {
            k[len(name) + 1 :]: weights.pop(k) for k in list(weights) if k.startswith(name + ".")
        }
        module.load_state_dict(state, strict=True)
        module.eval().requires_grad_(False).to(device)
    if weights:
        raise ValueError("Unexpected weight keys")
    return components


class Transcriber:
    def __init__(self, voice_python=".venv-voice/bin/python"):
        from transformers import AutoModelForCausalLM, AutoProcessor

        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8, 0):
            raise RuntimeError(
                "The released decoder requires a CUDA device of compute capability 8.0 or newer."
            )
        self.device = torch.device("cuda:0")
        self.dtype = torch.bfloat16
        self.voice_python = Path(voice_python).absolute()
        if not self.voice_python.is_file():
            raise FileNotFoundError(f"Missing voice environment {self.voice_python}")
        root = Path("weights/moss_joint")
        self.base = verify_model("moss_joint")
        path = verify_adapter()
        self.processor = AutoProcessor.from_pretrained(
            root, local_files_only=True, trust_remote_code=True
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                root,
                local_files_only=True,
                trust_remote_code=True,
                dtype=self.dtype,
                attn_implementation="sdpa",
                use_safetensors=True,
            )
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
        if self.processor.feature_extractor.sampling_rate != SR:
            raise ValueError("Unexpected sample rate")
        parts = load_components(path, self.device)
        self.acoustic_layer = self.model.model.whisper_encoder.layers[15]
        self.acoustic_adapter = parts["early"]
        self.adapter = parts["late"]
        self.skip = parts["skip"]
        self.penalty = parts["text"]
        self.diarizer = NeuralDiarizer(str(self.device))

    def inputs(self, wave):
        messages = [
            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": PROMPT}]}
        ]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.processor(
            text=prompt,
            audio=[wave],
            device=str(self.device),
            max_length=self.model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        ).to(self.device)

    def speaker_features(self, wave):
        p = self.diarizer(wave)
        with TemporaryDirectory(prefix="twinscale-") as folder:
            root = Path(folder)
            samples, posterior, output = (
                root / "wave.npy",
                root / "activity.npy",
                root / "voices.npz",
            )
            np.save(samples, wave, allow_pickle=False)
            np.save(posterior, p, allow_pickle=False)
            subprocess.run(
                [
                    str(self.voice_python),
                    "-B",
                    "-m",
                    "twinscale.voice",
                    str(samples),
                    str(posterior),
                    str(output),
                ],
                check=True,
            )
            with np.load(output, allow_pickle=False) as values:
                return p, values["totals"], values["seconds"]

    @torch.inference_mode()
    def transcribe(self, path):
        from . import decoder

        path = Path(path)
        duration = sf.info(path).duration
        if not 0.1 <= duration <= 90 * 60:
            raise ValueError("Expected a recording of 0.1 seconds to 90 minutes.")
        start = time.monotonic()
        wave = audio(dict(audio=path, duration=duration, channel=0))
        early_calls, late_calls = [], []
        # Register the skip tap first, so it sees layer 16 before the early FiLM update.
        with ExitStack() as stack:
            stack.enter_context(connect(self, self.skip))
            changed = stack.enter_context(penalize_repeats(self.model, self.penalty))
            stack.enter_context(torch.autocast("cuda", dtype=self.dtype))
            inputs = self.inputs(wave)
            prefix = inputs["input_ids"].shape[1]
            maximum = min(65536, self.model.config.text_config.max_position_embeddings - prefix)
            if maximum < 1:
                raise ValueError("Audio prefix leaves no room for output tokens")
            with torch.autocast("cuda", enabled=False):
                bank = self.speaker_features(wave)
                late = condition(bank, len(wave), inputs["audio_feature_lengths"], self.device)
                early = condition(bank, len(wave), None, self.device, stride=2)
                stack.enter_context(
                    acoustic_hook(self.acoustic_layer, self.acoustic_adapter, early, early_calls)
                )

            def adapt(_layer, _args, output):
                late_calls.append(1)
                return self.adapter(output, *late)

            stack.enter_context(self.model.model.vq_adaptor.register_forward_hook(adapt))
            if not decoder.fits(self.model, inputs, maximum):
                raise RuntimeError(
                    "Insufficient free CUDA memory for the complete recording and generation budget."
                )
            output = decoder.generate(self.model, inputs, maximum)
        if len(early_calls) != 1 or len(late_calls) != 1:
            raise RuntimeError("Expected exactly one call per speaker adapter")
        raw = self.processor.tokenizer.decode(output, skip_special_tokens=True).strip()
        segments, parsing = parse(raw, duration)
        return record(
            path.stem,
            path.name,
            duration,
            "zh",
            segments,
            raw_transcript=raw,
            **parsing,
            generation_calls=1,
            backend="cuda_graph",
            prompt_tokens=prefix,
            generated_tokens=len(output),
            audio_tokens=int(inputs["audio_feature_lengths"].sum()),
            token_penalties=int(changed),
            prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
            terminates=bool(
                len(output) and output[-1].item() == self.model.generation_config.eos_token_id
            ),
            elapsed_s=time.monotonic() - start,
            revision=self.base["sha"],
            adapter_sha256=ADAPTER_SHA,
        )
