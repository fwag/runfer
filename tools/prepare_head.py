"""Prepare the data of the model head (final hyper-connection mixer + lm_head): cache extracts and golden file.

Usage:
    tools/.venv/bin/python -I tools/prepare_head.py [--tokens A,B,C] [--cache DIR] [--force]

Steps (each is skipped when its output exists, unless --force):
  a. CACHE/head.safetensors: the 3 tensors of model.language_model.hyper_connection_mixer.*;
  b. CACHE/lm_head.safetensors: lm_head.weight, BF16 [248320, 2048] (1 GB, untied from the embedding);
  c. data/golden_sky_head.safetensors, from an oracle run over all 40 layers
     (tools/reference.py --layers 40 --head). The same run rewrites the golden of layer 39
     into target/scratch/ and checks that it is identical to data/golden_sky_layer39.safetensors.
     With --tokens other than the sky prompt (see tools/prepare_layer.py): the run writes
     CACHE/golden_TAG_layer39 and CACHE/golden_TAG_head instead (no data/ file to compare with).
All 40 layers must already be prepared (tools/prepare_layer.py). The network is only used
through tools/extract.py (HTTP Range reads of the pinned revision).
"""
import argparse
import importlib.util
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

TOOLS = Path(__file__).resolve().parent


def load_by_path(name):
    """`python -I` does not put this directory on sys.path: load a sibling script by path."""
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_layer_tokens(text):
    return [int(t) for t in text.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=prepare_layer_tokens, default=None,
                        help="comma-separated token IDs (default: the sky prompt 1719,12515,369)")
    parser.add_argument("--cache", default="data/cache", help="cache directory (default data/cache)")
    parser.add_argument("--force", action="store_true", help="redo steps whose outputs exist")
    args = parser.parse_args()
    cache = Path(args.cache)
    cache = cache if cache.is_absolute() else Path.cwd() / cache
    cache.mkdir(parents=True, exist_ok=True)

    prepare_layer, extract = load_by_path("prepare_layer"), load_by_path("extract")
    sequence = args.tokens or prepare_layer.SKY
    default = sequence == prepare_layer.SKY
    reference = prepare_layer.load_by_path("reference")
    config = reference.load_config()
    last = config.num_hidden_layers - 1
    prepare_layer.check_previous_layers(last + 1, cache, config)
    root = prepare_layer.ROOT
    started = time.monotonic()
    weight_map = None
    outputs = []

    for step, name, tensors in (("a", "head", None), ("b", "lm_head", [reference.LM_HEAD])):
        path = cache / f"{name}.safetensors"
        outputs.append(path)
        if path.exists() and not args.force:
            print(f"{step}. skip {path.name} (exists)")
            continue
        weight_map = weight_map or extract.weight_map()
        names = tensors or sorted(k for k in weight_map if k.startswith(reference.MIXER))
        print(f"{step}. {len(names)} tensors for {path.name}")
        extract.extract(str(path), names, weight_map)

    golden = prepare_layer.golden_path(cache, sequence, "head")
    outputs.append(golden)
    if golden.exists() and not args.force:
        print(f"c. skip {golden.name} (exists)")
    else:
        scratch = root / "target/scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        # The sky run only recomputes layer 39 to compare it; another sequence keeps it.
        pattern = scratch / "golden_sky_layer{k}.safetensors" if default else \
            prepare_layer.golden_path(cache, sequence, "layer{k}")
        cmd = [sys.executable, "-I", str(TOOLS / "reference.py"), "--tokens", ",".join(map(str, sequence)),
               "--layers", str(last + 1), "--head", "--cache", str(cache), "--golden-layers", str(last),
               "--out", str(pattern), "--head-out", str(golden.relative_to(root))]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        if default:
            # Regression: the layer-39 golden recomputed in this run is the versioned one.
            fresh = load_file(scratch / f"golden_sky_layer{last}.safetensors")
            old = load_file(root / f"data/golden_sky_layer{last}.safetensors")
            assert fresh.keys() == old.keys() and all(torch.equal(fresh[k], old[k]) for k in old), \
                f"golden of layer {last} changed"
            print(f"regression: golden_sky_layer{last} identical to data/ ({len(old)} tensors, torch.equal)")

    print(f"\nhead prepared in {time.monotonic() - started:.0f} s")
    for path in outputs:
        print(f"  {path}  {prepare_layer.size_mb(path)}")
    print(f"  peak RSS of the oracle run: "
          f"{resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024:.0f} MB")


if __name__ == "__main__":
    main()
