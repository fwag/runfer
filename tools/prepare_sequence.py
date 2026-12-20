"""Prepare everything the Rust CLI needs to run an arbitrary token sequence through all 40 layers + head.

Usage:
    tools/.venv/bin/python -I tools/prepare_sequence.py --tokens A,B,C [--cache DIR] [--force]

Steps, in order (each reuses what the existing files already have, nothing is downloaded twice):
  1. the embedding rows of the sequence (CACHE/embedding.TAG.safetensors);
  2. layers 0..39 with tools/prepare_layer.py --no-golden: the experts and n-gram rows that
     the sequence needs and no other file has (CACHE/experts_layer{k}.TAG.safetensors,
     CACHE/ngram_layer{k}.TAG.safetensors; no file when nothing is missing);
  3. tools/prepare_head.py: one oracle run over the 40 layers and the head, which writes
     CACHE/golden_TAG_layer39.safetensors and CACHE/golden_TAG_head.safetensors, and prints
     the oracle's top-10 for every position.
Then it prints the top-10 of the last position (the next token) and the total time.
The sequence must not be the sky prompt (that one is prepared by prepare_layer.py / prepare_head.py).
TAG is the first 8 hex digits of the SHA-1 of the comma-joined IDs (see tools/prepare_layer.py).

Cost: step 2 runs the oracle up to layer k to learn the router choices of layer k, so the
oracle work is quadratic in the number of layers (820 layer evaluations); measured for 4 tokens: 18 min.
Layers already prepared for this sequence are skipped, so an interrupted run can be repeated;
a layer where nothing was missing (no file written) is simply recomputed.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import importlib.util

TOOLS = Path(__file__).resolve().parent


def load_by_path(name):
    """`python -I` does not put this directory on sys.path: load a sibling script by path."""
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, "-I", *cmd], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", required=True, help="comma-separated token IDs")
    parser.add_argument("--cache", default="data/cache", help="cache directory (default data/cache)")
    parser.add_argument("--force", action="store_true", help="rebuild the files of this sequence")
    args = parser.parse_args()
    prepare_layer = load_by_path("prepare_layer")
    sequence = prepare_layer.parse_tokens(args.tokens)
    if sequence == prepare_layer.SKY:
        sys.exit("the sky prompt is prepared by tools/prepare_layer.py N and tools/prepare_head.py")
    reference = prepare_layer.load_by_path("reference")
    layers = reference.load_config().num_hidden_layers
    cache = Path(args.cache)
    cache = cache if cache.is_absolute() else Path.cwd() / cache
    tag = reference.sequence_tag(sequence)
    print(f"sequence {sequence}, tag {tag}", flush=True)

    started = time.monotonic()
    common = ["--tokens", ",".join(map(str, sequence)), "--cache", str(cache)]
    force = ["--force"] if args.force else []
    for k in range(layers):
        t0 = time.monotonic()
        run(str(TOOLS / "prepare_layer.py"), str(k), *common, "--no-golden", *force)
        print(f"== layer {k}/{layers - 1} done in {time.monotonic() - t0:.0f} s "
              f"(total {time.monotonic() - started:.0f} s)", flush=True)
    if args.force:   # prepare_head --force would also download lm_head again: delete our golden instead
        for name in ("layer%d" % (layers - 1), "head"):
            prepare_layer.golden_path(cache, sequence, name).unlink(missing_ok=True)
    run(str(TOOLS / "prepare_head.py"), *common)

    # The oracle's top-10 of the last position, from the golden file.
    import torch
    from safetensors.torch import load_file
    golden = load_file(prepare_layer.golden_path(cache, sequence, "head"))
    encoding = reference.load_by_path("tokens").build_encoding()
    probs = golden["logits"][-1].softmax(dim=-1)
    print(f"\noracle top-10 after {sequence}:")
    for rank, (t, logit) in enumerate(zip(golden["top_ids"][-1].tolist(), golden["top_logits"][-1].tolist()), 1):
        print(f"  {rank:2d}. id {t:6d} {reference.decode_token(encoding, t)!r:18s} "
              f"logit {logit:9.4f}  p {probs[t].item():.6f}")

    new = sorted(p for p in cache.glob(f"*.{tag}.safetensors")) + sorted(cache.glob(f"golden_{tag}_*.safetensors"))
    print(f"\nsequence {sequence} (tag {tag}) prepared in {time.monotonic() - started:.0f} s; files:")
    for path in dict.fromkeys(new):
        print(f"  {path}  {prepare_layer.size_mb(path)}")


if __name__ == "__main__":
    main()
