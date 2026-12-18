"""Check/download the approved isolated translation pilot; never change app defaults.

  .venv/bin/python scripts/setup_audio_translator.py --check
  .venv/bin/python scripts/setup_audio_translator.py --download

Accept repository access and run `hf auth login` locally first. Tokens are never
printed or written by this utility. No PyTorch installation or inference occurs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import httpx
from huggingface_hub import HfApi, get_token, snapshot_download

REPOSITORY = "ai4bharat/indictrans2-en-indic-dist-200M"
REVISION = "2cfd0a20057756d756bf3e53528f492afc52f91a"
ROOT = Path(__file__).resolve().parents[1]
FILES = ["config.json", "generation_config.json", "configuration_indictrans.py", "modeling_indictrans.py",
         "tokenization_indictrans.py", "tokenizer_config.json", "special_tokens_map.json",
         "dict.SRC.json", "dict.TGT.json", "model.SRC", "model.TGT", "model.safetensors", "LICENSE", "README.md"]


def check_access():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    token = get_token()
    result = dict(repository=REPOSITORY, revision=REVISION, authenticated=bool(token), enabled=False)
    try:
        info = HfApi().model_info(REPOSITORY, revision=REVISION, token=token)
        if info.sha != REVISION:
            return dict(result, status="blocked", error_code="revision_mismatch")
        headers = {"Authorization": "Bearer " + token} if token else {}
        with httpx.Client(trust_env=False, follow_redirects=True, timeout=20) as client:
            response = client.head(f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/config.json", headers=headers)
        if response.status_code in (401, 403):
            if token and response.status_code == 403:
                return dict(result, status="blocked", error_code="model_approval_required", http_status=403,
                            message="Local credentials are present, but this account/token has not been granted model access. Accept access on the model page with the same account and allow gated-repository reads in token settings. No new token needs to be shared in chat.")
            return dict(result, status="blocked", error_code="model_access_required", http_status=response.status_code,
                        message="Accept access on the model page, then run hf auth login locally. Keep the token out of chat.")
        response.raise_for_status()
        return dict(result, status="accessible", gated=info.gated)
    except Exception as exc:
        # Avoid serializing authentication headers or arbitrary exception response bodies.
        return dict(result, status="blocked", error_code="access_check_failed", error_type=type(exc).__name__,
                    message="Could not check model access. Verify network connectivity and local Hugging Face login.")


def download(directory):
    result = check_access()
    if result["status"] != "accessible":
        return result
    directory = Path(directory)
    try:
        snapshot_download(REPOSITORY, revision=REVISION, local_dir=directory,
                          allow_patterns=FILES, token=get_token(), max_workers=2)
        missing = [name for name in FILES if not (directory / name).is_file()]
        if missing:
            return dict(result, status="blocked", error_code="incomplete_download", missing=missing)
        checksums = {}
        for name in FILES:
            with (directory / name).open("rb") as stream:
                checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = dict(repository=REPOSITORY, revision=REVISION, sha256=checksums,
                        enabled=False, accuracy_verified=False, latency_verified=False, ram_verified=False)
        temporary = directory / "pilot-manifest.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
        temporary.replace(directory / "pilot-manifest.json")
        return dict(result, status="downloaded", directory=str(directory),
                    message="Downloaded for the isolated pilot only; production remains unchanged until accuracy, latency and RAM checks pass.")
    except Exception as exc:
        return dict(result, status="blocked", error_code="download_failed", error_type=type(exc).__name__,
                    message="Model download failed. Rerunning resumes supported partial downloads; no backend was enabled.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--download", action="store_true")
    parser.add_argument("--directory", type=Path, default=ROOT / "data" / "translation_pilot" / REVISION)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = download(args.directory) if args.download else check_access()
    output = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf8")
    print(output, end="")
    return 0 if result["status"] in {"accessible", "downloaded"} else 2


if __name__ == "__main__":
    sys.exit(main())
