# Attribution and component terms

TwinScale-ASR is an independent research implementation by [SleepwalkingNote](https://github.com/SleepwalkingNote). Its original code and documentation are released under the [MIT license](LICENSE). The project is not endorsed by the upstream model or corpus authors.

## Project adapters

The v1.0.0 release file `twinscale-direct-v1.safetensors` contains the trained early and late FiLM adapters, the acoustic skip and the token repetition penalty. It is distributed separately under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). Credit SleepwalkingNote, TwinScale-ASR v1.0.0, and retain the corpus credits below. SHA-256 for the 100,449,936-byte file is `01720c1bd9c52051704f6a0fe8a8ef5927141b63dd1b168d32affb2a81cb0522`.

The export preserves the evaluation tensors exactly. It excludes the frozen backbone, training-only heads, optimizer state, recording-specific voice vectors and transcripts.

## Runtime dependencies

These materials are downloaded from their respective publishers. They retain their upstream terms.

| Component | Pinned revision or asset | Upstream terms |
|---|---|---|
| [OpenMOSS-Team, MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) | [10304d9](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [NVIDIA, Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | [52a4326](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) | [OpenMDW 1.1, model card and terms](https://huggingface.co/nvidia/Nemotron-3-Diarization) |
| [PalabraAI, ReDimNet2](https://github.com/PalabraAI/redimnet2) | [c5bbe0b](https://github.com/PalabraAI/redimnet2/tree/c5bbe0b76e37df698c403f8844e41304ceab6307) and [B6 VoxCeleb2 LM](https://github.com/PalabraAI/redimnet2/releases/tag/v1.0.0) | [MIT source license](https://github.com/PalabraAI/redimnet2/blob/c5bbe0b76e37df698c403f8844e41304ceab6307/LICENSE) and the linked publisher's checkpoint terms |

## Data and scoring

- [AliMeeting, OpenSLR 119](https://www.openslr.org/119/), the Mandarin M2MeT meeting corpus. The distribution lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [AISHELL-4, OpenSLR 111](https://www.openslr.org/111/), the Mandarin conference speech corpus. The distribution lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Experiments use first-channel audio, derived activity features, single-speaker clips and simulated mixtures during development. The repository shares only numerical evaluation counts and public meeting identifiers from the tests.
- We acknowledge [MeetEval](https://github.com/fgnt/meeteval) for permutation-aware scoring and [dscore](https://github.com/nryant/dscore) for the md-eval distribution.
