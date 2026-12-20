"""Prepare the data of one layer N (linear or full attention): cache extracts and golden file.

Usage:
    tools/.venv/bin/python -I tools/prepare_layer.py N [--tokens A,B,C] [--cache DIR] [--force] [--no-golden]

Steps (each is skipped when its output exists, unless --force):
  a. CACHE/layer{N}.safetensors: every tensor of the layer except the routed
     experts and the n-gram tables (the names come from the checkpoint index);
     for a full-attention layer (3, 7, ...) this includes the self_attn.indexer.*
     tensors, which the oracle needs;
  b. CACHE/ngram_layer{N}.safetensors: the n-gram rows of the sequence (PLE layers only);
  c. CACHE/experts_layer{N}.safetensors: the experts chosen by the router of layer N,
     learned by running the oracle on layers 0..N (tools/reference.py --report-experts);
  d. the golden file of layer N, from a second oracle run.
Layers 1..N-1 must already be prepared (layer 0 lives in data/). The network is only
used through tools/extract.py (HTTP Range reads of the pinned revision).

--tokens: the sequence (default: the sky prompt 1719,12515,369, whose files have the plain
names above and the golden goes to data/). For any other sequence, N may be 0 and:
  - the embedding rows are extracted first (CACHE/embedding.TAG.safetensors);
  - the experts and n-gram rows go to CACHE/experts_layer{N}.TAG.safetensors and
    CACHE/ngram_layer{N}.TAG.safetensors, and hold ONLY what no other file has (a file is
    written only if something is missing; data/ is never modified, layer 0 included);
  - the golden goes to CACHE/golden_TAG_layer{N}.safetensors (not versioned);
  TAG is the first 8 hex digits of the SHA-1 of the comma-joined IDs; the IDs are also
  in the file metadata ("sequence"). --force rebuilds the TAG files of the step (deleting
  them first). --no-golden skips step d (the golden doubles the oracle time).
"""
import argparse
import importlib.util
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

from safetensors import safe_open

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
        stems = [f"experts_layer{k}"] + ([f"ngram_layer{k}"] if k + 1 in config.ple_layer_ids else [])
        missing += [str(cache / f"{stem}.safetensors") for stem in stems
                    if not cache_files(cache, stem)]
        if not (cache / f"layer{k}.safetensors").exists():
            missing.append(str(cache / f"layer{k}.safetensors"))
    if missing:
        sys.exit("layers before %d are not prepared; missing:\n  %s\nrun tools/prepare_layer.py "
                 "K for the missing layers, in increasing order" % (n, "\n  ".join(missing)))


def cache_files(cache, stem):
    return load_by_path("reference").cache_files(cache, stem)


def sequence_tag(sequence):
    return load_by_path("reference").sequence_tag(sequence)


def own_path(cache, stem, sequence):
    """The file this sequence writes: the plain name for the sky prompt, else stem.TAG."""
    if sequence == SKY:
        return cache / f"{stem}.safetensors"
    return cache / f"{stem}.{sequence_tag(sequence)}.safetensors"


def golden_path(cache, sequence, name):
    """Golden file `name` (layer{k} or head) of a sequence: data/golden_sky_* or CACHE/golden_TAG_*."""
    if sequence == SKY:
        return ROOT / f"data/golden_sky_{name}.safetensors"
    return cache / f"golden_{sequence_tag(sequence)}_{name}.safetensors"


def parse_tokens(text):
    return [int(t) for t in text.split(",")]


def prepare_embedding(sequence, cache, extract, force=False):
    """Extract the embedding rows of the sequence that data/ and the cache do not have.

    Writes CACHE/embedding.TAG.safetensors with only those rows (nothing if none is missing;
    the sky prompt is all in data/embedding.safetensors). Returns the path if written.
    """
    reference = load_by_path("reference")
    own = own_path(cache, "embedding", sequence)
    if own.exists() and force:
        own.unlink()
    available = set()
    for path in [ROOT / "data/embedding.safetensors"] + cache_files(cache, "embedding"):
        with safe_open(path, "pt") as f:
            available.update(json.loads(f.metadata()["rows:" + reference.EMBEDDING]))
    missing = sorted(set(sequence) - available)
    if not missing:
        print(f"embedding: all {len(set(sequence))} rows already extracted")
        return None
    print(f"embedding: extracting rows {missing}")
    extract.extract(str(own), [reference.EMBEDDING + "=" + ",".join(map(str, missing))],
                    metadata={"sequence": json.dumps(sequence)})
    return own


def run_oracle(cache, n, sequence, *extra):
    cmd = [sys.executable, "-I", str(TOOLS / "reference.py"), "--tokens", ",".join(map(str, sequence)),
           "--layers", str(n + 1), "--cache", str(cache), *extra]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=int)
    parser.add_argument("--tokens", type=parse_tokens, default=SKY,
                        help="comma-separated token IDs (default: the sky prompt 1719,12515,369)")
    parser.add_argument("--cache", default="data/cache", help="cache directory (default data/cache)")
    parser.add_argument("--golden-out", default=None,
                        help="golden file, with {k} for the layer (default: data/golden_sky_layer{k}"
                             ".safetensors, or CACHE/golden_TAG_layer{k}.safetensors for another sequence)")
    parser.add_argument("--force", action="store_true", help="redo steps whose outputs exist")
    parser.add_argument("--no-golden", action="store_true", help="skip step d (the golden file)")
    args = parser.parse_args()
    n, sequence = args.layer, args.tokens
    default = sequence == SKY
    cache = Path(args.cache)
    cache = cache if cache.is_absolute() else Path.cwd() / cache
    pattern = args.golden_out or str(golden_path(cache, sequence, "layer{k}"))
    pattern = Path(pattern)
    pattern = pattern if pattern.is_absolute() else Path.cwd() / pattern
    golden_out = Path(str(pattern).format(k=n))

    reference, extract = load_by_path("reference"), load_by_path("extract")
    config = reference.load_config()
    if not 0 <= n < config.num_hidden_layers or (n == 0 and default):
        sys.exit(f"layer must be in 1..{config.num_hidden_layers - 1} (layer 0 of the sky prompt is in "
                 f"data/); N = 0 is allowed with --tokens other than the sky prompt")
    check_previous_layers(n, cache, config)
    cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    prefix = reference.layer_prefix(n)
    has_ple = n + 1 in config.ple_layer_ids
    outputs = []

    # The embedding rows come first: the oracle needs them to run anything.
    embedding = prepare_embedding(sequence, cache, extract, args.force)
    if embedding:
        outputs.append(embedding)

    # a. every tensor of the layer except experts and n-gram tables (layer 0 is in data/)
    if n >= 1:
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
    else:
        print("a. layer 0 is in data/")

    # b. n-gram rows (PLE layers): only the rows no other file has
    if has_ple:
        ngram_path = own_path(cache, f"ngram_layer{n}", sequence)
        if ngram_path.exists() and not args.force:
            print(f"b. skip {ngram_path.name} (exists)")
            outputs.append(ngram_path)
        else:
            if ngram_path.exists():
                ngram_path.unlink()
            # The sky prompt's file is self-contained; another sequence adds to the existing ones.
            known = [] if default else cache_files(cache, f"ngram_layer{n}")
            _, rows, specs = reference.ngram_specs(config, sequence, n, cache, known)
            print(f"b. {len(rows)} n-gram rows to extract, in {len(specs)} shards")
            if specs:
                extract.extract(str(ngram_path), specs, metadata={"sequence": json.dumps(sequence)})
                outputs.append(ngram_path)
    else:
        print(f"b. layer {n} has no PLE")

    # c. experts chosen by the router of layer N (the ones that are not extracted yet)
    experts_path = own_path(cache, f"experts_layer{n}", sequence)
    report_path = cache / f"router_report_layer{n}.json"
    if experts_path.exists() and not args.force:
        print(f"c. skip {experts_path.name} (exists)")
        outputs.append(experts_path)
        report = None
    else:
        if experts_path.exists():
            experts_path.unlink()    # the oracle must see only the other files
        run_oracle(cache, n, sequence, "--report-experts", str(report_path))
        report = json.loads(report_path.read_text())
        report_path.unlink()
        # The sky prompt's file is self-contained; another sequence adds what is missing.
        wanted = report["expert_ids"] if default else report["missing"]
        ids = ",".join(map(str, wanted))
        print(f"c. {len(report['expert_ids'])} experts chosen, {len(wanted)} to extract: {ids}")
        if wanted:
            extract.extract(str(experts_path), [prefix + "mlp.experts.gate_up_proj=" + ids,
                                                prefix + "mlp.experts.down_proj=" + ids],
                            metadata={"sequence": json.dumps(sequence)})
            outputs.append(experts_path)

    # d. golden file
    if args.no_golden:
        print("d. skip the golden file (--no-golden)")
    elif golden_out.exists() and not args.force:
        print(f"d. skip {golden_out.name} (exists)")
        outputs.append(golden_out)
    else:
        golden_out.parent.mkdir(parents=True, exist_ok=True)
        run_oracle(cache, n, sequence, "--golden-layers", str(n), "--out", str(pattern))
        outputs.append(golden_out)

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
