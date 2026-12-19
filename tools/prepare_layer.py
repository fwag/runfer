"""Prepare the data of one linear-attention layer N >= 1: cache extracts and golden file.

Usage:
    tools/.venv/bin/python -I tools/prepare_layer.py N [--cache DIR] [--force]

Steps (each is skipped when its output exists, unless --force):
  a. CACHE/layer{N}.safetensors: every tensor of the layer except the routed
     experts and the n-gram tables (the names come from the checkpoint index);
  b. CACHE/ngram_layer{N}.safetensors: the n-gram rows of the sequence (PLE layers only);
  c. CACHE/experts_layer{N}.safetensors: the experts chosen by the router of layer N,
     learned by running the oracle on layers 0..N (tools/reference.py --report-experts);
  d. the golden file of layer N, from a second oracle run.
Layers 1..N-1 must already be prepared (layer 0 lives in data/). The network is only
used through tools/extract.py (HTTP Range reads of the pinned revision).
"""
import argparse
import importlib.util
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
SKY = [1719, 12515, 369]


def load_by_path(name):
    """`python -I` does not put this directory on sys.path: load a sibling script by path."""
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def size_mb(path):
    return f"{path.stat().st_size / 2**20:.1f} MB"


def check_previous_layers(n, cache, config):
    missing = []
    for k in range(1, n):
        if config.layer_types[k] != "linear_attention":
            sys.exit(f"layer {k} (before {n}) is full attention: not implemented yet")
        names = [f"layer{k}", f"experts_layer{k}"] + ([f"ngram_layer{k}"] if k + 1 in config.ple_layer_ids else [])
        missing += [str(cache / f"{name}.safetensors") for name in names
                    if not (cache / f"{name}.safetensors").exists()]
    if missing:
        sys.exit("layers before %d are not prepared; missing:\n  %s\nrun tools/prepare_layer.py "
                 "K for the missing layers, in increasing order" % (n, "\n  ".join(missing)))


def run_oracle(cache, n, *extra):
    cmd = [sys.executable, "-I", str(TOOLS / "reference.py"), "--tokens", ",".join(map(str, SKY)),
           "--layers", str(n + 1), "--cache", str(cache), *extra]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=int)
    parser.add_argument("--cache", default="data/cache", help="cache directory (default data/cache)")
    parser.add_argument("--golden-out", default="data/golden_sky_layer{k}.safetensors",
                        help="golden file, with {k} for the layer")
    parser.add_argument("--force", action="store_true", help="redo steps whose outputs exist")
    args = parser.parse_args()
    n = args.layer
    cache = Path(args.cache)
    cache = cache if cache.is_absolute() else Path.cwd() / cache
    golden_out = Path(args.golden_out.format(k=n))
    golden_out = golden_out if golden_out.is_absolute() else Path.cwd() / golden_out

    reference, extract = load_by_path("reference"), load_by_path("extract")
    config = reference.load_config()
    if n < 1 or n >= config.num_hidden_layers:
        sys.exit(f"layer must be in 1..{config.num_hidden_layers - 1} (layer 0 is in data/)")
    if config.layer_types[n] != "linear_attention":
        sys.exit(f"layer {n} is full attention: not implemented yet")
    check_previous_layers(n, cache, config)
    cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    prefix = reference.layer_prefix(n)
    has_ple = n + 1 in config.ple_layer_ids
    outputs = []

    # a. every tensor of the layer except experts and n-gram tables
    weights_path = cache / f"layer{n}.safetensors"
    outputs.append(weights_path)
    if weights_path.exists() and not args.force:
        print(f"a. skip {weights_path.name} (exists)")
    else:
        weight_map = extract.weight_map()
        names = sorted(k for k in weight_map if k.startswith(prefix)
                       and not k.startswith(prefix + "mlp.experts.")
                       and ".ngram_embedding.shard_" not in k)
        print(f"a. {len(names)} tensors of layer {n}")
        extract.extract(str(weights_path), names, weight_map)

    # b. n-gram rows (PLE layers)
    if has_ple:
        ngram_path = cache / f"ngram_layer{n}.safetensors"
        outputs.append(ngram_path)
        if ngram_path.exists() and not args.force:
            print(f"b. skip {ngram_path.name} (exists)")
        else:
            _, rows, specs = reference.ngram_specs(config, SKY, n, cache)
            print(f"b. {len(rows)} n-gram rows in {len(specs)} shards")
            extract.extract(str(ngram_path), specs)
    else:
        print(f"b. layer {n} has no PLE")

    # c. experts chosen by the router of layer N
    experts_path = cache / f"experts_layer{n}.safetensors"
    outputs.append(experts_path)
    report_path = cache / f"router_report_layer{n}.json"
    if experts_path.exists() and not args.force:
        print(f"c. skip {experts_path.name} (exists)")
        report = None
    else:
        run_oracle(cache, n, "--report-experts", str(report_path))
        report = json.loads(report_path.read_text())
        report_path.unlink()
        ids = ",".join(map(str, report["expert_ids"]))
        print(f"c. {len(report['expert_ids'])} experts: {ids}")
        extract.extract(str(experts_path), [prefix + "mlp.experts.gate_up_proj=" + ids,
                                            prefix + "mlp.experts.down_proj=" + ids])

    # d. golden file
    outputs.append(golden_out)
    if golden_out.exists() and not args.force:
        print(f"d. skip {golden_out.name} (exists)")
    else:
        golden_out.parent.mkdir(parents=True, exist_ok=True)
        pattern = Path(args.golden_out)
        pattern = pattern if pattern.is_absolute() else Path.cwd() / pattern
        run_oracle(cache, n, "--golden-layers", str(n), "--out", str(pattern))

    print(f"\nlayer {n} prepared in {time.monotonic() - started:.0f} s")
    for path in outputs:
        print(f"  {path}  {size_mb(path)}")
    if report:
        for t in report["per_token"]:
            print(f"  token {t['token']}: experts {t['experts']}  p8 {t['p8']:.6f} "
                  f"p9 {t['p9']:.6f} margin {t['margin']:.3e}")
    print(f"  peak RSS of the oracle runs: "
          f"{resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024:.0f} MB")


if __name__ == "__main__":
    main()
