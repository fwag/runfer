"""Compare the Rust output for ID 7 with a NumPy FP32 evaluation and the transformers oracle."""
from pathlib import Path
import json
import struct
import subprocess
import numpy as np

root = Path(__file__).resolve().parent
raw = (root / "data/layer0.safetensors").read_bytes()
length, = struct.unpack_from("<Q", raw)
header = json.loads(raw[8:8 + length])
prefix = "model.language_model.layers.0.attn_hyper_connection."

def tensor(name):
    meta = header[name]
    start, end = meta["data_offsets"]
    assert meta["dtype"] == "BF16"
    buf = memoryview(raw)[8 + length + start:8 + length + end]
    bits = np.frombuffer(buf, dtype="<u2").astype("<u4") << 16
    return bits.view("<f4").reshape(meta["shape"])

x = tensor("embedding_id_7")[0]
streams = np.tile(x, (4, 1))
normalized = streams / np.sqrt(np.mean(streams**2, axis=1, keepdims=True) + 1e-6)
normalized *= 1 + tensor(prefix + "hc_norm.weight").reshape(4, -1)
low = tensor(prefix + "input_mix_weight_down.weight") @ normalized.ravel() / 4
low = low / (1 + np.exp(-low))
scores = tensor(prefix + "input_mix_weight_up.weight") @ low
expected = (normalized / (1 + np.exp(-scores.reshape(4, -1)))).mean(axis=0)

actual = np.array(json.loads(subprocess.check_output(
    ["cargo", "run", "--release", "--quiet"], cwd=root
)), dtype=np.float32)
assert actual.shape == expected.shape == (2048,)
np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
print("First 5 components:", actual[:5])
print("Max absolute error:", np.max(np.abs(actual - expected)))

# Compare end-to-end from the independently computed gate for a one-token prefix.
raw = (root / "data/qkv.safetensors").read_bytes()
length, = struct.unpack_from("<Q", raw)
header = json.loads(raw[8:8 + length])
linear = "model.language_model.layers.0.linear_attn."
projected = tensor(linear + "in_proj_qkv.weight") @ expected
kernel = tensor(linear + "conv1d.weight")[:, 0, :]
padded = np.pad(projected[:, None], ((0, 0), (3, 0)))
convolved = (kernel * padded).sum(axis=1)
activated = convolved / (1 + np.exp(-convolved))
outputs = json.loads(subprocess.check_output(
    ["cargo", "run", "--release", "--quiet", "--", "--qkv"], cwd=root
))
for name, ref in zip(("query", "key", "value"), np.split(activated, [2048, 4096])):
    result = np.asarray(outputs[name], dtype=np.float32)
    assert result.shape == ref.shape
    np.testing.assert_allclose(result, ref, rtol=2e-5, atol=2e-5)
    print(name, "shape", result.shape, "max_abs", np.max(np.abs(result - ref)))

steps = json.loads(subprocess.check_output(
    ["cargo", "run", "--release", "--quiet", "--", "--tokens=7,7", "--qkv"], cwd=root
))
assert len(steps) == 2 and steps[0] == outputs
pair = np.stack([projected, projected], axis=1)
windows = np.lib.stride_tricks.sliding_window_view(
    np.pad(pair, ((0, 0), (3, 0))), 4, axis=1
)
z = np.einsum("ctk,ck->ct", windows, kernel)
ref_pair = z / (1 + np.exp(-z))
for i, step in enumerate(steps):
    values = np.asarray(step["query"] + step["key"] + step["value"], dtype=np.float32)
    np.testing.assert_allclose(values, ref_pair[:, i], rtol=2e-5, atol=2e-5)
    print("position", i, "Q[0]", values[0], "max_abs", np.max(np.abs(values - ref_pair[:, i])))

heads = json.loads(subprocess.check_output(
    ["cargo", "run", "--release", "--quiet", "--", "--tokens=7,7", "--heads"], cwd=root
))
assert len(heads) == 2
for i, step in enumerate(heads):
    for name, vec in zip(("query", "key", "value"), np.split(ref_pair[:, i], [2048, 4096])):
        ref = vec.reshape(-1, 128)
        if name in ("query", "key"):
            ref = ref / np.sqrt(np.sum(ref**2, axis=1, keepdims=True) + 1e-6)
        if name == "query":
            ref = ref / np.sqrt(128)
        np.testing.assert_allclose(step[name], ref, rtol=2e-5, atol=2e-5)
print("Q/K/V heads verified at both positions")

# --- Comparison with the transformers oracle (tools/reference.py) ----------
# Up to here Rust and NumPy are two transcriptions of the same interpretation.
# Here the comparison is against values produced by the official code.
raw = (root / "data/golden_layer0.safetensors").read_bytes()
length, = struct.unpack_from("<Q", raw)
header = json.loads(raw[8:8 + length])

def golden(name):
    meta = header[name]
    assert meta["dtype"] == "F32"
    start, end = meta["data_offsets"]
    return np.frombuffer(raw, "<f4", (end - start) // 4, 8 + length + start).reshape(meta["shape"])

def report(label, actual, ref, tol=2e-5):
    actual = np.asarray(actual, dtype=np.float32)
    assert actual.shape == ref.shape, (label, actual.shape, ref.shape)
    np.testing.assert_allclose(actual, ref, rtol=tol, atol=tol, err_msg=label)
    print(f"oracle  {label:18s} max_abs {np.max(np.abs(actual - ref)):.2e}")

report("mixed", actual, golden("mixed")[0], tol=1e-4)
for i, step in enumerate(steps):
    for name in ("query", "key", "value"):
        report(f"pos{i} {name}", step[name], golden(name)[i])
for i, step in enumerate(heads):
    report(f"pos{i} query_heads", step["query"], golden("query_heads")[i])
    report(f"pos{i} key_heads", step["key"], golden("key_heads")[i])
print("Rust matches the transformers oracle at both positions")

# --- Step 1: Gated DeltaNet decay and beta -----------------------------------
def read_safetensors(path):
    """All tensors of a file as FP32 arrays (BF16 converted without loss)."""
    data = path.read_bytes()
    size, = struct.unpack_from("<Q", data)
    tensors = {}
    for name, meta in json.loads(data[8:8 + size]).items():
        if name == "__metadata__":
            continue
        start, end = (8 + size + o for o in meta["data_offsets"])
        if meta["dtype"] == "BF16":
            bits = np.frombuffer(data[start:end], "<u2").astype("<u4") << 16
            array = bits.view("<f4")
        else:
            assert meta["dtype"] == "F32"
            array = np.frombuffer(data[start:end], "<f4")
        tensors[name] = array.reshape(meta["shape"])
    return tensors

w = read_safetensors(root / "data/gates.safetensors")
linear = "model.language_model.layers.0.linear_attn."
a = w[linear + "in_proj_a.weight"] @ expected          # expected = mixed computed in NumPy
b = w[linear + "in_proj_b.weight"] @ expected
# stable softplus: log(1 + e^x) = max(x, 0) + log1p(e^-|x|)
softplus = np.maximum(a + w[linear + "dt_bias"], 0) + np.log1p(np.exp(-np.abs(a + w[linear + "dt_bias"])))
numpy_gates = {
    "log_decay": -np.exp(w[linear + "A_log"]) * softplus,
    "beta": 1 / (1 + np.exp(-b)),
}
numpy_gates["decay"] = np.exp(numpy_gates["log_decay"])

rust_gates = json.loads(subprocess.check_output(
    ["cargo", "run", "--release", "--quiet", "--", "--gates"], cwd=root
))
for name in ("log_decay", "decay", "beta"):
    rust = np.asarray(rust_gates[name], dtype=np.float32)
    assert rust.shape == (32,)
    np.testing.assert_allclose(rust, numpy_gates[name], rtol=2e-5, atol=2e-5, err_msg=name)
    print(f"numpy   {name:18s} max_abs {np.max(np.abs(rust - numpy_gates[name])):.2e}")
    # The oracle sequence is [7, 7]: the coefficients skip the convolution,
    # so they are equal at both positions. Compare with the first one.
    report(name, rust, golden(name)[0])
print("Head 0:", {k: float(rust_gates[k][0]) for k in ("log_decay", "decay", "beta")})

# --- Real prompt "the sky is" (token IDs 1719, 12515, 369) -------------------
sky = read_safetensors(root / "data/golden_sky_layer0.safetensors")
expected_shapes = {
    "mixed": (3, 2048), "query": (3, 2048), "key": (3, 2048), "value": (3, 4096),
    "query_heads": (3, 16, 128), "key_heads": (3, 16, 128),
    "log_decay": (3, 32), "decay": (3, 32), "beta": (3, 32),
}
for name, shape in expected_shapes.items():
    assert sky[name].shape == shape, (name, sky[name].shape, shape)
for name in ("mixed", "beta"):
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert not np.allclose(sky[name][i], sky[name][j]), (name, i, j)
print("sky oracle: shapes ok, the three positions are distinct")
print("sky beta[:, :3]:", sky["beta"][:, :3].tolist())

def run_sky(*flags):
    return json.loads(subprocess.check_output(
        ["cargo", "run", "--release", "--quiet", "--", "--tokens=1719,12515,369", *flags],
        cwd=root,
    ))

sky_mixed = run_sky()
sky_qkv_gates = run_sky("--qkv", "--gates")
sky_heads = run_sky("--heads")
assert len(sky_mixed) == len(sky_qkv_gates) == len(sky_heads) == 3
report("sky mixed", sky_mixed, sky["mixed"], tol=1e-4)
for name in ("query", "key", "value", "log_decay", "decay", "beta"):
    report(f"sky {name}", [p[name] for p in sky_qkv_gates], sky[name])
report("sky query_heads", [p["query"] for p in sky_heads], sky["query_heads"])
report("sky key_heads", [p["key"] for p in sky_heads], sky["key_heads"])
print("Rust matches the transformers oracle at all 3 positions of 'the sky is'")
