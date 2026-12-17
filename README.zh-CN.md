# TwinScale-ASR

**面向中文长会议的双尺度说话人条件语音识别**

[English](README.md) · [增量权重](https://github.com/SleepwalkingNote/TwinScale-ASR/releases/tag/v1.0.0) · [展示图](docs/direct-overview.pdf) · [学习图](docs/direct-dimensions.pdf) · [逐层维度](docs/dimensions.zh.md)

输入一段会议录音，模型在一次自回归生成中给出起止时间、说话人编号和正文。项目采用 Direct 结构，保留说话人活动、声纹、两处 FiLM 适配器、声学跨层连接和文本防重复。解码时不维护跨话轮身份表，也不在生成后合并编号或改写转写。

![双尺度调制与跨层融合网络](docs/direct-overview-preview.png)

## 完整会议测试

| 数据集 | 场数 | cpCER | DER | 完整结束 | 持续额外编号 |
|---|---:|---:|---:|---:|---:|
| AliMeeting Test | 20 | 15.2231% | 13.5751% | 20/20 | 0 |
| AISHELL-4 Test | 20 | 15.3477% | 11.1655% | 20/20 | 3 |

使用原速录音的第 0 通道。每场只生成一次。cpCER 用总编辑错误除以总参考字符。运行 `python tools/summarize.py` 即可从[逐场计数](results/meetings.csv)复算结果，不需要 GPU。详见[评测说明](results/README.md)。

前端最多输出 8 条活动轨迹，Qwen3 自行生成编号。轨迹与输出编号没有固定映射，生成的编号数量可能超过 8 个。AISHELL-4 中两场会议出现持续拆号。模型使用整场声纹特征，适合离线识别。

## 安装与推理

建议使用 Linux x86-64、Python 3.11、libsndfile 和计算能力至少为 8.0 的 NVIDIA GPU。评测采用 RTX 4090。整会生成需要为音频前缀和自回归输出预留显存。解码器调用了 PyTorch 的底层注意力接口，请使用指定版本。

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

在项目根目录下执行。第二个环境只用于 ReDimNet2 声纹提取。准备命令下载固定版本的模型及源码并校验文件，MOSS 使用本地已核对的自定义模型代码。请先阅读[上游来源与许可](NOTICE.md)。准备完成后可本地推理。

若服务器下载受限，可以先在能联网的机器上用 Python 3.11 执行 `python -m twinscale.artifacts`，再将 `weights/` 和 `.tools/` 两个目录复制到服务器项目根目录，执行 `.venv/bin/python -m twinscale.artifacts --verify-only` 离线校验。只下载项目增量权重时可加 `--adapter-only`。

输出 JSON 中的 `segments` 包含每段的 `start`、`end`、`speaker_id` 和 `text`。时间单位为秒。若 `terminates` 为假，输出可能不完整，程序保留部分结果并返回退出码 2。输出文件须使用新路径。

## 从调制到解码

- Nemotron 给出每 10 ms 的活动概率。ReDimNet2 从高置信独说片段提取 192 维声纹。
- 在 Whisper 第 16 层之后和 VQAdaptor 之后分别接入 20 ms 与 80 ms 的 FiLM。每处先独立调制八路，再展平为 3,072 维并拼接 3 维场景信息。
- AcousticSkip 把第 16 层的特征按四帧求均值，与晚期投影和说话人条件进行门控融合。Qwen3 直接生成时间戳、编号和文字。文本防重复模块只调整词元分数。

![十秒音频逐层张量尺寸](docs/direct-dimensions-preview.png)

发布内容包含推理代码、项目增量权重、架构图、离线测试和逐场数值，不包含录音、原始转写、第三方基础权重或完整训练流程。原始软件与文档采用 [MIT](LICENSE)，增量权重单独采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。
