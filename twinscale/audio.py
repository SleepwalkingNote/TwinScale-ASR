"""First-channel waveform I/O and the native time-stamped turn format."""

import math
import re
import numpy as np
import soundfile as sf

SR = 16000


def audio(row):
    with sf.SoundFile(row["audio"]) as f:
        rate = f.samplerate
        f.seek(round(row.get("offset", 0) * rate))
        n = round(row["duration"] * rate)
        channel = row.get("channel", 0)
        if f.channels > 1 and n > rate * 30:
            # Keep one mono vector and at most 30 seconds of multichannel PCM in memory.
            x = np.empty(min(n, max(0, f.frames - f.tell())), np.float32)
            index = 0
            while index < len(x):
                block = f.read(min(len(x) - index, rate * 30), always_2d=True, dtype="float32")
                if not len(block):
                    break
                x[index : index + len(block)] = block[:, channel]
                index += len(block)
            x = x[:index]
        else:
            x = f.read(n, always_2d=True, dtype="float32")[:, channel]
        if len(x) < n - 1:
            raise ValueError(f"Truncated audio: {row['audio']}")
    if rate != SR:
        from scipy.signal import resample_poly

        g = math.gcd(SR, rate)
        x = resample_poly(x, SR // g, rate // g)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid waveform")
    return np.ascontiguousarray(x, dtype=np.float32)


def segment(a, b, speaker, text=""):
    return dict(
        start=round(float(a), 5), end=round(float(b), 5), speaker_id=str(speaker), text=text.strip()
    )


def record(uid, path, duration, language, segments, **extra):
    segments = sorted(segments, key=lambda s: (s["start"], s["end"], s["speaker_id"]))
    if not all(0 <= s["start"] < s["end"] <= duration + 0.001 for s in segments):
        raise ValueError(f"Bad timestamp in {uid}")
    return dict(
        id=uid,
        audio=str(path),
        duration=duration,
        language=language,
        speakers=list(dict.fromkeys(s["speaker_id"] for s in segments)),
        segments=segments,
        **extra,
    )


TIME = r"[0-9]+(?:\.[0-9]+)?"
TRANSCRIPT = re.compile(rf"\[({TIME})\]\[(S[0-9]+)\](.*?)\[({TIME})\]", re.S)
PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


def parse(raw, duration):
    result, dropped, malformed, clipped, cursor = [], 0, 0, 0, 0
    for match in TRANSCRIPT.finditer(raw):
        malformed += int(bool(raw[cursor : match.start()].strip()))
        a, who, text, b = match.groups()
        a, b = float(a), float(b)
        within = min(b, duration)
        if not text.strip() or not 0 <= a < within:
            dropped += 1
        else:
            part = segment(a, within, who, text)
            if part["end"] > part["start"]:
                clipped += int(b > duration)
                result.append(part)
            else:
                dropped += 1
        cursor = match.end()
    malformed += int(bool(raw[cursor:].strip()))
    return result, dict(dropped_spans=dropped, malformed_blocks=malformed, clipped_ends=clipped)
