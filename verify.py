"""Confronta l'output Rust su ID 7 con una valutazione NumPy in FP32."""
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
print("Prime 5 componenti:", actual[:5])
print("Errore assoluto massimo:", np.max(np.abs(actual - expected)))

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
    ["cargo", "run", "--release", "--quiet", "--", "--two-tokens"], cwd=root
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
    ["cargo", "run", "--release", "--quiet", "--", "--two-tokens", "--heads"], cwd=root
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
print("Teste Q/K/V verificate per entrambe le posizioni")

# --- Confronto con l'oracolo di transformers (tools/reference.py) -----------
# Fin qui Rust e NumPy sono due trascrizioni della stessa interpretazione.
# Qui il confronto è con i valori prodotti dal codice ufficiale.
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
    print(f"oracolo {label:18s} max_abs {np.max(np.abs(actual - ref)):.2e}")

report("mixed", actual, golden("mixed")[0], tol=1e-4)
for i, step in enumerate(steps):
    for name in ("query", "key", "value"):
        report(f"pos{i} {name}", step[name], golden(name)[i])
for i, step in enumerate(heads):
    report(f"pos{i} query_heads", step["query"], golden("query_heads")[i])
    report(f"pos{i} key_heads", step["key"], golden("key_heads")[i])
print("Rust coincide con l'oracolo transformers su entrambe le posizioni")
