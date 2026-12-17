"""Prepare and verify the exact runtime inputs. Downloads only on explicit request."""

import argparse
import hashlib
import json
from pathlib import Path
from http.client import HTTPException
import shutil
import tarfile
import tempfile
import time
import urllib.request

MODELS = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
RELEASE = "https://github.com/SleepwalkingNote/TwinScale-ASR/releases/download/v1.0.0"
ADAPTER = Path("weights/twinscale-direct-v1.safetensors")
ADAPTER_SHA = "01720c1bd9c52051704f6a0fe8a8ef5927141b63dd1b168d32affb2a81cb0522"
REDIM = Path(".tools/redimnet2")
VOICE = Path("weights/b6-vox2-lm.pt")
VOICE_SHA = "bc45f032099f3c9f0fb6ad756bca23daeeba456d00c515056e388824ef36f41b"
ARCHIVE = Path(".tools/redimnet2.tar.gz")
ARCHIVE_SHA = "dcd287948a327e9432357045485b11f2b2c787603d8fbe30b8b02dc7a927ff77"
SOURCE = "https://codeload.github.com/PalabraAI/redimnet2/tar.gz/c5bbe0b76e37df698c403f8844e41304ceab6307"
VOICE_URL = "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b6-vox2-lm.pt"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matches(path, info):
    if not path.is_file() or path.stat().st_size != info["size"]:
        return False
    if "lfs" in info:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == info["lfs"]["sha256"]
    return (
        hashlib.sha1(f"blob {info['size']}\0".encode() + path.read_bytes()).hexdigest()
        == info["blobId"]
    )


def verify_model(key):
    info = MODELS[key]
    for f in info["siblings"]:
        file = Path("weights", key, f["rfilename"])
        if not matches(file, f):
            raise ValueError(f"Missing or incorrect file {file}. Run python -m twinscale.artifacts")
    return info


def verify_adapter():
    if not ADAPTER.is_file() or sha(ADAPTER) != ADAPTER_SHA:
        raise ValueError(
            f"Missing or incorrect adapter {ADAPTER}. Run python -m twinscale.artifacts"
        )
    return ADAPTER


def voice_sources(install=False):
    if not ARCHIVE.is_file() or sha(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("Missing or incorrect ReDimNet2 archive")
    seen = set()
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        for member in tar:
            name = member.name.partition("/")[2]
            if not member.isfile() or not (
                name == "LICENSE" or (name.startswith("redimnet2/") and name.endswith(".py"))
            ):
                continue
            if ".." in Path(name).parts or Path(name).is_absolute():
                raise ValueError("Invalid archive path")
            path = REDIM / name
            content = tar.extractfile(member).read()
            if install:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            if not path.is_file() or path.read_bytes() != content:
                raise ValueError(f"Unverified source {path}")
            seen.add(name)
    if "redimnet2/__init__.py" not in seen:
        raise ValueError("Incomplete ReDimNet2 source")
    if any(
        p.relative_to(REDIM).as_posix() not in seen for p in (REDIM / "redimnet2").rglob("*.py")
    ):
        raise ValueError("Unexpected source in ReDimNet2 directory")


def verify_voice():
    voice_sources()
    if not VOICE.is_file() or sha(VOICE) != VOICE_SHA:
        raise ValueError("Missing or incorrect ReDimNet2 B6 weights")
    return VOICE


class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    """Follow GitHub and Hub CDN redirects only over HTTPS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("Refusing insecure download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, path, check):
    if path.is_file() and check(path):
        return
    print("Downloading", path, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS download")
    opener = urllib.request.build_opener(HTTPSOnly())
    request = urllib.request.Request(url, headers={"User-Agent": "TwinScale-ASR/1.0"})
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        part = Path(directory) / "payload.part"
        for attempt in range(3):
            try:
                with opener.open(request, timeout=60) as response, part.open("wb") as dst:
                    shutil.copyfileobj(response, dst, length=1024 * 1024)
                if not check(part):
                    raise ValueError(f"Hash failed for {path}")
                part.replace(path)
                return
            except (OSError, HTTPException, ValueError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Could not fetch or verify {path}") from exc
                print(f"Retrying {path} after {type(exc).__name__}", flush=True)
                time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-only", action="store_true", help="Never access the network.")
    p.add_argument(
        "--adapter-only", action="store_true", help="Only check or fetch the project weights."
    )
    args = p.parse_args()
    if not args.verify_only:
        fetch(f"{RELEASE}/{ADAPTER.name}", ADAPTER, lambda p: sha(p) == ADAPTER_SHA)
    verify_adapter()
    if not args.adapter_only:
        for key, info in MODELS.items():
            if not args.verify_only:
                for f in info["siblings"]:
                    file = Path("weights", key, f["rfilename"])
                    fetch(
                        f"https://huggingface.co/{info['id']}/resolve/{info['sha']}/{file.name}",
                        file,
                        lambda p: matches(p, f),
                    )
            verify_model(key)
        if not args.verify_only:
            fetch(SOURCE, ARCHIVE, lambda p: sha(p) == ARCHIVE_SHA)
            voice_sources(install=True)
            fetch(VOICE_URL, VOICE, lambda p: sha(p) == VOICE_SHA)
        verify_voice()
    print("All requested files verified.")


if __name__ == "__main__":
    main()
