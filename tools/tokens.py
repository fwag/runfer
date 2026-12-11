"""Tokenize a text with the Qwen4 vocabulary (tiktoken, no special tokens).

Usage:
    tools/.venv/bin/python -I tools/tokens.py "the sky is"

Prints JSON with the token ids and the decoded piece of each id. The vocab
file tiktoken.model is downloaded once from the same repo revision as the
weights into tools/.cache/. No code from the repo is downloaded or executed:
the pre-tokenization regex below is copied from the official tokenizer source.
"""
import json
import sys
import urllib.request
from pathlib import Path

import tiktoken
import tiktoken.load

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"  # same as in tools/extract.py
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/tiktoken.model"
CACHE = Path(__file__).resolve().parent / ".cache" / "tiktoken.model"

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
       r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+"
       r"|\s+(?!\S)"
       r"|\s+")


def vocab_path():
    """Download the vocab file on first use."""
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL) as response:
            CACHE.write_bytes(response.read())
    return CACHE


def build_encoding():
    ranks = tiktoken.load.load_tiktoken_bpe(str(vocab_path()))
    return tiktoken.Encoding("qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens={})


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    encoding = build_encoding()
    ids = encoding.encode(sys.argv[1])
    pieces = [encoding.decode_single_token_bytes(i).decode("utf-8", errors="replace") for i in ids]
    print(json.dumps({"ids": ids, "pieces": pieces}, ensure_ascii=False))


if __name__ == "__main__":
    main()
