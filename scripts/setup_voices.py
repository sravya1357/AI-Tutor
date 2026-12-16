"""Install the three curated voices and retain model cards and file checksums.

Run from the project root: python scripts/setup_voices.py [en te hi]
Only this explicit setup command downloads voice files; lesson requests stay offline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import httpx
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from media_learning import DEFAULT_VOICES

INDIAN_ENGLISH_REPO = "navgurukul-ai-labs/text-to-speech-en-IN-piper"
INDIAN_ENGLISH_REVISION = "a4ff93ef95684b5dafc3800b99fb78a6b4c30235"
INDIAN_ENGLISH_MODEL = "en_IN-dataset=spicor-english-base=ljspeech-epochs=1089.onnx"
INDIAN_ENGLISH_FILES = {
    INDIAN_ENGLISH_MODEL: (".onnx", "e19debae94b70ecc9d22603820373c4dc9bfceb4de8675e1138d2072fca11494"),
    INDIAN_ENGLISH_MODEL + ".json": (".onnx.json", "108c16883ad72e74f8c1894dd75b045fc955d4c3b338e4a501737cf6c85ce99e"),
    "README.md": (".MODEL_CARD", "4827073642d73c7c8e257863b5d87fbee9041eee89d59f0a3694fd8c89f0728d"),
}


def download_verified(client, url, target, expected):
    """Install a pinned asset atomically; reject incomplete or altered data."""
    if target.exists():
        with target.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() == expected:
                return
    temp = target.with_suffix(target.suffix + ".part")
    try:
        checksum = hashlib.sha256()
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with temp.open("wb") as output:
                for chunk in response.iter_bytes(1024 * 1024):
                    output.write(chunk)
                    checksum.update(chunk)
        if checksum.hexdigest() != expected:
            raise ValueError(f"Checksum verification failed for {target.name}; no model was installed.")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def main():
    from piper_tts.download_voices import download_voice
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("languages", nargs="*", choices=list(DEFAULT_VOICES))
    args = parser.parse_args()
    directory = Path(os.getenv("PIPER_VOICE_DIR", "data/voices"))
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with httpx.Client(follow_redirects=True, timeout=30, trust_env=False) as client:
        for language in args.languages or DEFAULT_VOICES:
            # The setup utility intentionally downloads only the curated catalog.
            name = DEFAULT_VOICES[language]
            if language == "en":
                base = f"https://huggingface.co/{INDIAN_ENGLISH_REPO}/resolve/{INDIAN_ENGLISH_REVISION}/"
                for remote, (suffix, expected) in INDIAN_ENGLISH_FILES.items():
                    download_verified(client, base + remote, directory / (name + suffix), expected)
                url = base + "README.md"
            else:
                download_voice(name, directory)
                locale, voice, quality = name.split("-")
                url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{locale[:2]}/{locale}/{voice}/{quality}/MODEL_CARD"
                response = client.get(url)
                response.raise_for_status()
                (directory / f"{name}.MODEL_CARD").write_text(response.text, encoding="utf8")
            hashes = {}
            for suffix in (".onnx", ".onnx.json"):
                with (directory / (name + suffix)).open("rb") as source:
                    hashes[suffix] = hashlib.file_digest(source, "sha256").hexdigest()
            manifest[language] = {"voice": name, "model_card": url, "sha256": hashes}
            if language == "en":
                manifest[language].update(repository=INDIAN_ENGLISH_REPO, revision=INDIAN_ENGLISH_REVISION, license="agpl-3.0")
            print(f"Installed {language}: {name}", flush=True)
    target = directory / "installed-voices.json"
    previous = json.loads(target.read_text()) if target.exists() else {}
    target.write_text(json.dumps({**previous, **manifest}, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
