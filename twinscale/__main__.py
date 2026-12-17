"""Transcribe a meeting in a single pass on the first visible CUDA device."""

import argparse
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input", type=Path, help="Input WAV or other libsndfile audio. Uses the first channel."
    )
    p.add_argument("output", type=Path, help="New JSON output file")
    p.add_argument(
        "--voice-python", default=".venv-voice/bin/python", help="Python with torchaudio installed"
    )
    args = p.parse_args()
    if not args.input.is_file():
        p.error("Input file not found")
    if args.output.exists() or args.input.resolve() == args.output.resolve():
        p.error("Choose a new output file")
    from .engine import Transcriber

    result = Transcriber(args.voice_python).transcribe(args.input)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as dst:
        json.dump(result, dst, ensure_ascii=False, indent=2, allow_nan=False)
        dst.write("\n")
    print(
        f"{len(result['segments'])} turns, {len(result['speakers'])} labels, EOS={result['terminates']}"
    )
    if not result["terminates"]:
        print("The generation limit was reached. The output may be incomplete.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
