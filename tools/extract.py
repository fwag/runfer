"""Copy tensors from the official checkpoint into a small safetensors file.

Usage:
    python tools/extract.py OUTPUT.safetensors TENSOR_NAME [TENSOR_NAME ...]

Uses HTTP Range requests to download only the header of each shard involved
and the bytes of the requested tensors. Bytes are copied without conversion:
dtype, shape and names stay those of the checkpoint, so Rust and Python read
exactly the same values as the reference.
"""
import json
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


def write_safetensors(path, tensors):
    """tensors: list of (name, dtype, shape, raw bytes)."""
    header, offset = {}, 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header["__metadata__"] = {"source": f"{REPO}@{REVISION}"}
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)  # the spec requires 8-byte alignment
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for *_, data in tensors:
            f.write(data)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    output, names = sys.argv[1], sys.argv[2:]
    weight_map = json.loads(fetch("model.safetensors.index.json"))["weight_map"]
    headers, tensors = {}, []
    for name in names:
        shard = weight_map[name]
        if shard not in headers:
            headers[shard] = shard_header(shard)
        header, data_start = headers[shard]
        meta = header[name]
        start, end = meta["data_offsets"]
        data = fetch(shard, data_start + start, data_start + end)
        tensors.append((name, meta["dtype"], meta["shape"], data))
        print(f"{name}: {meta['dtype']} {meta['shape']} from {shard}", file=sys.stderr)
    write_safetensors(output, tensors)


if __name__ == "__main__":
    main()
