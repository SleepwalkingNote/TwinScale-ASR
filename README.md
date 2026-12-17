# TwinScale-ASR

**Single-pass Mandarin meeting transcription with speaker labels and timestamps.**

[中文说明](README.zh-CN.md) · [Download adapters](https://github.com/SleepwalkingNote/TwinScale-ASR/releases/tag/v1.0.0) · [Architecture](docs/direct-overview.pdf) · [Evaluation](results/README.md)

TwinScale-ASR conditions [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) on speaker activity and voice embeddings at two resolutions. One channel of a meeting recording goes in. One sequence of timed speaker turns comes out.

```text
[4.16][S02]我们先看第一项。[6.40]
[6.12][S01]好。[6.65]
```

This fabricated example shows the native format. Time intervals can overlap. Labels are local to a recording.

![Dual-scale speaker-conditioned acoustic path, independent FiLM slots and gated skip connection](docs/direct-overview-preview.png)

## Results

Direct inference, first channel, one generation per full meeting. Lower is better for both error rates.

| Test set | Meetings | cpCER | DER | Completed |
| --- | ---: | ---: | ---: | ---: |
| AliMeeting | 20 | 15.2231% | 13.5751% | 20/20 |
| AISHELL-4 | 20 | 15.3477% | 11.1655% | 20/20 |

Run `python tools/summarize.py` to recompute the table from [per-meeting counts](results/meetings.csv) using the Python standard library. [Scoring details and limitations](results/README.md) include speaker fragmentation and the scope of the release validation.

## Quick start

Use **Linux x86-64, Python 3.11, libsndfile and an NVIDIA GPU** with compute capability 8.0 or newer. The evaluated runtime used a CUDA-enabled PyTorch 2.8.0 build on RTX 4090. Long recordings need additional GPU memory. The decoder uses a private PyTorch attention operator, so keep the pinned versions.

Run from the repository root. The speaker embedding subprocess uses its own torchaudio environment.

```bash
git clone https://github.com/SleepwalkingNote/TwinScale-ASR.git
cd TwinScale-ASR
python3.11 -m venv .venv
python3.11 -m venv .venv-voice
.venv/bin/python -m pip install -r requirements.txt
.venv-voice/bin/python -m pip install -r requirements-voice.txt

.venv/bin/python -m twinscale.artifacts
.venv/bin/python -m twinscale.artifacts --verify-only
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m twinscale meeting.wav outputs/meeting.json
```

The preparation step downloads the [project adapters](https://github.com/SleepwalkingNote/TwinScale-ASR/releases/download/v1.0.0/twinscale-direct-v1.safetensors) and pinned [upstream models and source](NOTICE.md). It checks the release SHA-256, Hub file digests and ReDimNet2 archive before use. Review the upstream code and terms first. The MOSS loader enables `trust_remote_code` on the verified local snapshot. After preparation, inference uses local files.

For a server with limited network access, prepare the files on a connected machine first. The download command needs only Python 3.11. Copy both `weights/` and `.tools/` to the repository root on the server, then run `.venv/bin/python -m twinscale.artifacts --verify-only`. To retrieve only the project checkpoint, use `python -m twinscale.artifacts --adapter-only`.

The input must be readable by libsndfile. The loader selects channel zero and resamples to 16 kHz. Choose a new JSON file for each run. The command refuses to overwrite an existing file. If the token limit is reached, it writes the partial result with `terminates=false` and exits with status 2.

### Python

```python
from twinscale.engine import Transcriber

model = Transcriber()
result = model.transcribe("meeting.wav")
for turn in result["segments"]:
    print(turn["start"], turn["end"], turn["speaker_id"], turn["text"])
```

Use one sequential transcription per model instance. Input audio and speaker features are processed locally. The voice subprocess exchanges arrays through a temporary directory. Treat generated transcripts as sensitive.

## Architecture

1. [Nemotron](https://huggingface.co/nvidia/Nemotron-3-Diarization) estimates eight activity tracks. [ReDimNet2 B6](https://github.com/PalabraAI/redimnet2) extracts voice vectors from confident single-speaker regions.
2. The **20 ms** adapter modulates Whisper layer 16 features independently for each track. The **80 ms** adapter operates after the final Whisper layer and four-frame projection. Each adapter mixes the eight contributions with global silence, solo and overlap probabilities.
3. A gated **AcousticSkip** combines the early features, projection and speaker conditions. Qwen3 directly generates timestamps, labels and text. A small text-only penalty discourages copying the most recent token.

The Direct path has no cross-turn speaker identity table, label merging or transcript reranking. Eight acoustic tracks do not impose an eight-label decoding cap. People can receive multiple labels, especially in long meetings. This is offline transcription with access to the full recording.

[Overview PDF](docs/direct-overview.pdf) · [Overview SVG](docs/direct-overview.svg) · [Layer dimensions in Chinese](docs/direct-dimensions.pdf) · [Detailed notes](docs/dimensions.zh.md)

## Release scope

This release includes inference code, 25,109,825 trained parameters plus one calibration scalar in a separate SafeTensors asset, offline tests and per-meeting evaluation counts. It excludes training data, raw transcripts, third-party weights and the training pipeline.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The original software and documentation use the [MIT license](LICENSE). The separately distributed project adapters use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [credits and component terms](NOTICE.md).
