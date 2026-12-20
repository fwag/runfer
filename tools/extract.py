"""Copy tensors from the official checkpoint into a small safetensors file.

Usage:
    python tools/extract.py OUTPUT.safetensors TENSOR_SPEC [TENSOR_SPEC ...]

TENSOR_SPEC is either NAME (the whole tensor) or NAME=I,J,K (only the slices
I, J, K along dimension 0, e.g. embedding rows or single MoE experts).

Uses HTTP Range requests to download only the header of each shard involved
and the bytes of the requested tensors. Bytes are copied without conversion:
dtype, shape and names stay those of the checkpoint, so Rust and Python read
exactly the same values as the reference.

With NAME=I,J,K the output tensor keeps the name, has shape [k, *rest] and
holds the selected slices in the given order. Slice i of a tensor with shape
[d0, *rest] is contiguous, so one Range request per index is enough. The
indices are recorded in __metadata__ under the key "rows:NAME" as a JSON list.
"""
import json
import math
import struct
import sys
import urllib.request

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"  # same as in the README
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"


def fetch(path, start=None, end=None):
    """Download a file, or only bytes [start, end) when given."""
    request = urllib.request.Request(BASE + path)
    if start is not None:
        request.add_header("Range", f"bytes={start}-{end - 1}")  # Range is inclusive
    with urllib.request.urlopen(request) as response:
        data = response.read()
    if start is not None and len(data) != end - start:
        raise RuntimeError(f"{path}: expected {end - start} bytes, got {len(data)}")
    return data


def shard_header(shard):
    """Return (JSON header, offset where the data starts) of a shard."""
    (length,) = struct.unpack("<Q", fetch(shard, 0, 8))
    return json.loads(fetch(shard, 8, 8 + length)), 8 + length


def write_safetensors(path, tensors, extra_metadata=None):
    """tensors: list of (name, dtype, shape, raw bytes)."""
    header, offset = {}, 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header["__metadata__"] = {"source": f"{REPO}@{REVISION}", **(extra_metadata or {})}
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)  # the spec requires 8-byte alignment
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for *_, data in tensors:
            f.write(data)


def weight_map():
    """Tensor name -> shard file, from the checkpoint index."""
    return json.loads(fetch("model.safetensors.index.json"))["weight_map"]


def extract(output, specs, weights=None, metadata=None):
    """Write the tensors named by `specs` (NAME or NAME=I,J,K) into the safetensors `output`.

    `metadata` (str -> str) is stored in the header next to the rows: lists, e.g. the token sequence."""
    weights = weights or weight_map()
    headers, tensors = {}, []
    metadata = dict(metadata or {})
    for spec in specs:
        name, _, rows = spec.partition("=")
        shard = weights[name]
        if shard not in headers:
            headers[shard] = shard_header(shard)
        header, data_start = headers[shard]
        meta = header[name]
        start, end = meta["data_offsets"]
        if not rows:
            data = fetch(shard, data_start + start, data_start + end)
            shape = meta["shape"]
            print(f"{name}: {meta['dtype']} {shape} from {shard}", file=sys.stderr)
        else:
            indices = [int(i) for i in rows.split(",")]
            d0, *rest = meta["shape"]
            assert all(0 <= i < d0 for i in indices), f"{name}: index out of range [0, {d0})"
            size = (end - start) // d0  # bytes per slice: prod(rest) * itemsize
            assert size * d0 == end - start and size % max(math.prod(rest), 1) == 0
            data = b"".join(fetch(shard, data_start + start + i * size,
                                  data_start + start + (i + 1) * size) for i in indices)
            shape = [len(indices), *rest]
            metadata[f"rows:{name}"] = json.dumps(indices)
            print(f"{name}: {meta['dtype']} {shape} (indices {indices}) from {shard}",
                  file=sys.stderr)
        tensors.append((name, meta["dtype"], shape, data))
    write_safetensors(output, tensors, metadata)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    extract(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    main()
