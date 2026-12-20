"""Compare the Rust output with NumPy FP32 evaluations and the transformers oracle."""
from pathlib import Path
import json
import struct
import subprocess
import numpy as np

root = Path(__file__).resolve().parent

def read_metadata(path):
    """The __metadata__ section of a safetensors header (string -> string)."""
    with open(path, "rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(size)).get("__metadata__", {})

def read_safetensors(path):
    """All tensors of a file as FP32 arrays (BF16 converted without loss);
    I64 tensors stay int64."""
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
        elif meta["dtype"] == "I64":
            array = np.frombuffer(data[start:end], "<i8")
        else:
            assert meta["dtype"] == "F32"
            array = np.frombuffer(data[start:end], "<f4")
        tensors[name] = array.reshape(meta["shape"])
    return tensors

def run(tokens, layers=1, head=False):
    """Run the Rust program once on a sequence: a list with one object per
    position of the last layer (or of the model head, with head=True)."""
    command = ["cargo", "run", "--release", "--quiet", "--", f"--tokens={tokens}", f"--layers={layers}"]
    if head:
        command.append("--head")
    out = subprocess.check_output(command, cwd=root)
    return json.loads(out)

def report(label, actual, ref, tol=1e-4):
    """Scale-aware check, the same as compare_with_golden in src/layer.rs:
    |a - e| <= tol * max(1, max|e|) + tol * |e| element by element, and the
    relative error norm ||a - e|| / ||e|| <= 2e-5 (worst measured: 1.25e-5, layer 35 attn_out).
    The norm is the sharp check; the element-wise bound (tol 1e-4, above the
    worst element noise measured, 4.9e-5) catches a few wrong elements.

    FP32 dot products over 2048-8192 terms differ by summation order by a
    few ulps *of the magnitude of the tensor*, not of each element: in the
    deep layers the streams reach ~40, so a fixed absolute tolerance would
    fail on noise (measured: relative error flat at ~2.5e-6 over 40 layers,
    max abs error up to 8.4e-5 only because the values are larger)."""
    actual = np.asarray(actual, dtype=np.float32)
    assert actual.shape == ref.shape, (label, actual.shape, ref.shape)
    diff = np.abs(actual.astype(np.float64) - ref)
    scale = max(1.0, float(np.max(np.abs(ref))))
    bound = tol * scale + tol * np.abs(ref)
    norm = float(np.linalg.norm(ref))
    rel = float(np.linalg.norm(diff)) / norm if norm > 0 else float(np.linalg.norm(diff))
    assert np.all(diff <= bound), f"{label}: max abs {diff.max():.2e} (scale {scale:.2e})"
    assert rel <= 2e-5, f"{label}: relative error {rel:.2e}"
    print(f"{label:24s} max_abs {diff.max():.2e}  rel {rel:.2e}")

# The three Rust runs; everything below compares against these.
rust7 = run("7")
rust77 = run("7,7")
rust_sky = run("1719,12515,369")
assert (len(rust7), len(rust77), len(rust_sky)) == (1, 2, 3)

# --- Layer 0 mixed output for ID 7, in NumPy ---------------------------------
layer0 = read_safetensors(root / "data/layer0.safetensors")
prefix = "model.language_model.layers.0.attn_hyper_connection."
embed = "model.language_model.embed_tokens.weight"
table_path = root / "data/embedding.safetensors"
row_ids = json.loads(read_metadata(table_path)["rows:" + embed])
x = read_safetensors(table_path)[embed][row_ids.index(7)]
streams = np.tile(x, (4, 1))
normalized = streams / np.sqrt(np.mean(streams**2, axis=1, keepdims=True) + 1e-6)
normalized *= 1 + layer0[prefix + "hc_norm.weight"].reshape(4, -1)
low = layer0[prefix + "input_mix_weight_down.weight"] @ normalized.ravel() / 4
low = low / (1 + np.exp(-low))
scores = layer0[prefix + "input_mix_weight_up.weight"] @ low
expected = (normalized / (1 + np.exp(-scores.reshape(4, -1)))).mean(axis=0)

actual = np.array(rust7[0]["mixed"], dtype=np.float32)
assert actual.shape == expected.shape == (2048,)
np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
print("First 5 components:", actual[:5])
print("Max absolute error:", np.max(np.abs(actual - expected)))

# --- Q/K/V of one token, from the independently computed mixed vector --------
qkv = read_safetensors(root / "data/qkv.safetensors")
linear = "model.language_model.layers.0.linear_attn."
projected = qkv[linear + "in_proj_qkv.weight"] @ expected
kernel = qkv[linear + "conv1d.weight"][:, 0, :]
padded = np.pad(projected[:, None], ((0, 0), (3, 0)))
convolved = (kernel * padded).sum(axis=1)
activated = convolved / (1 + np.exp(-convolved))
for name, ref in zip(("query", "key", "value"), np.split(activated, [2048, 4096])):
    result = np.asarray(rust7[0][name], dtype=np.float32)
    assert result.shape == ref.shape
    np.testing.assert_allclose(result, ref, rtol=2e-5, atol=2e-5)
    print(name, "shape", result.shape, "max_abs", np.max(np.abs(result - ref)))

# --- Two positions [7, 7]: the convolution history crosses positions ---------
for name in ("query", "key", "value"):
    assert rust77[0][name] == rust7[0][name]
pair = np.stack([projected, projected], axis=1)
windows = np.lib.stride_tricks.sliding_window_view(
    np.pad(pair, ((0, 0), (3, 0))), 4, axis=1
)
z = np.einsum("ctk,ck->ct", windows, kernel)
ref_pair = z / (1 + np.exp(-z))
for i, step in enumerate(rust77):
    values = np.asarray(step["query"] + step["key"] + step["value"], dtype=np.float32)
    np.testing.assert_allclose(values, ref_pair[:, i], rtol=2e-5, atol=2e-5)
    print("position", i, "Q[0]", values[0], "max_abs", np.max(np.abs(values - ref_pair[:, i])))

# Normalized heads at both positions.
for i, step in enumerate(rust77):
    for name, vec in zip(("query", "key"), np.split(ref_pair[:, i], [2048, 4096])):
        ref = vec.reshape(-1, 128)
        ref = ref / np.sqrt(np.sum(ref**2, axis=1, keepdims=True) + 1e-6)
        if name == "query":
            ref = ref / np.sqrt(128)
        np.testing.assert_allclose(step[name + "_heads"], ref, rtol=2e-5, atol=2e-5)
print("Q/K heads verified at both positions")

# --- Gated DeltaNet decay and beta, in NumPy ---------------------------------
w = read_safetensors(root / "data/gates.safetensors")
a = w[linear + "in_proj_a.weight"] @ expected          # expected = mixed computed in NumPy
b = w[linear + "in_proj_b.weight"] @ expected
# stable softplus: log(1 + e^x) = max(x, 0) + log1p(e^-|x|)
softplus = np.maximum(a + w[linear + "dt_bias"], 0) + np.log1p(np.exp(-np.abs(a + w[linear + "dt_bias"])))
numpy_gates = {
    "log_decay": -np.exp(w[linear + "A_log"]) * softplus,
    "beta": 1 / (1 + np.exp(-b)),
}
numpy_gates["decay"] = np.exp(numpy_gates["log_decay"])
for name in ("log_decay", "decay", "beta"):
    rust = np.asarray(rust7[0][name], dtype=np.float32)
    assert rust.shape == (32,)
    np.testing.assert_allclose(rust, numpy_gates[name], rtol=2e-5, atol=2e-5, err_msg=name)
    print(f"numpy   {name:18s} max_abs {np.max(np.abs(rust - numpy_gates[name])):.2e}")
print("Head 0:", {k: rust7[0][k][0] for k in ("log_decay", "decay", "beta")})

# --- Comparison with the transformers oracle (tools/reference.py) ------------
# Up to here Rust and NumPy are two transcriptions of the same interpretation.
# Here the comparison is against values produced by the official code.
# Every tensor of the golden file has a Rust key with the same name.
def compare_with_oracle(label, rust, golden_path):
    golden = read_safetensors(golden_path)
    for name, ref in golden.items():
        if name == "state":
            continue  # compared by the Rust test: too large for JSON
        if name == "ngram_rows":
            # Hashed table rows: exact integers (above 2^24, so not float-safe).
            rows = np.array([position[name] for position in rust], dtype=np.int64)
            assert rows.shape == ref.shape, (label, name, rows.shape, ref.shape)
            np.testing.assert_array_equal(rows, ref, err_msg=f"{label} {name}")
            print(f"{label + ' ' + name:24s} exact")
            continue
        if name == "indexer_selection":
            # Rust has no indexer: it attends to the causal selection, so the
            # oracle's indexer must have selected exactly the same tokens
            # (query i sees the keys 0..i, -1 in the unused slots).
            for i, row in enumerate(ref):
                assert sorted(row[row >= 0].tolist()) == list(range(i + 1)), (label, name, i)
            print(f"{label + ' ' + name:24s} == causal selection")
            continue
        if name == "attn_weights":
            # Golden [heads, seq, seq] with zeros above the diagonal; Rust prints
            # position i as [heads][i + 1]: pad with zeros to compare.
            heads, seq, _ = ref.shape
            padded = np.zeros((heads, seq, seq), dtype=np.float32)
            for i, position in enumerate(rust):
                assert [len(row) for row in position[name]] == [i + 1] * heads, (label, i)
                padded[:, i, : i + 1] = position[name]
            report(f"{label} {name}", padded, ref)
            continue
        if name == "expert_ids":
            # Routing decisions: exact match, no tolerance.
            ids = np.array([position[name] for position in rust], dtype=np.float32)
            assert ids.shape == ref.shape, (label, name, ids.shape, ref.shape)
            np.testing.assert_array_equal(ids, ref, err_msg=f"{label} {name}")
            print(f"{label + ' ' + name:24s} exact")
            continue
        report(f"{label} {name}", [position[name] for position in rust], ref)

compare_with_oracle("oracle", rust77, root / "data/golden_layer0.safetensors")
print("Rust matches the transformers oracle at both positions")

# --- Real prompt "the sky is" (token IDs 1719, 12515, 369) -------------------
sky = read_safetensors(root / "data/golden_sky_layer0.safetensors")
expected_shapes = {
    "mixed": (3, 2048), "query": (3, 2048), "key": (3, 2048), "value": (3, 4096),
    "query_heads": (3, 16, 128), "key_heads": (3, 16, 128),
    "log_decay": (3, 32), "decay": (3, 32), "beta": (3, 32),
    "core_attn_out": (3, 32, 128), "state": (3, 32, 128, 128),
    "z": (3, 4096), "attn_out": (3, 2048), "inject": (3, 4), "streams": (3, 8192),
    "moe_input": (3, 2048), "moe_inject": (3, 4), "router_logits": (3, 256),
    "expert_weights": (3, 8), "expert_ids": (3, 8),
    "expert_out": (3, 2048), "shared_expert_out": (3, 2048), "shared_gate": (3, 1),
    "moe_out": (3, 2048), "layer_out": (3, 8192),
}
for name, shape in expected_shapes.items():
    assert sky[name].shape == shape, (name, sky[name].shape, shape)
for name in ("mixed", "beta"):
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert not np.allclose(sky[name][i], sky[name][j]), (name, i, j)
print("sky oracle: shapes ok, the three positions are distinct")
print("sky beta[:, :3]:", sky["beta"][:, :3].tolist())

compare_with_oracle("sky", rust_sky, root / "data/golden_sky_layer0.safetensors")
print("Rust matches the transformers oracle at all 3 positions of 'the sky is'")

# --- Layers k >= 1, only those with their golden file AND cache extracts ------
# (full-attention layers too: their golden file also has attn_weights and
# indexer_selection, handled in compare_with_oracle)
# Running the CLI with --layers=k+1 for every k is O(N^2) (~6 min for 40
# layers), so only layers 1, 2, 3 and the deepest prepared layer are checked
# end to end here; the Rust test `all_prepared_layers_end_to_end_match_the_oracle`
# checks every layer with a single forward pass. Layer k runs on OUR output of
# layers 0..k-1, so errors accumulate. Layers with a PLE block also need
# ngram_layer{k} (the golden file has ngram_rows then).
def prepared(k):
    """None if layer k is ready for the check, else the reason it is not."""
    golden_path = root / f"data/golden_sky_layer{k}.safetensors"
    if not golden_path.exists():
        return f"no {golden_path.relative_to(root)}"
    needed = [f"layer{k}", f"experts_layer{k}"]
    if "ngram_rows" in read_safetensors(golden_path):
        needed.append(f"ngram_layer{k}")
    missing = [n for n in needed if not (root / f"data/cache/{n}.safetensors").exists()]
    if missing:
        return f"data/cache/ lacks {missing} (run tools/prepare_layer.py {k})"
    return None

# Deepest layer with every layer before it prepared too (the CLI needs 0..k).
deepest = 0
while deepest + 1 < 40 and prepared(deepest + 1) is None:
    deepest += 1
checked, skipped = [], []
for k in sorted({1, 2, 3, deepest}):
    if k == 0:
        continue
    reason = prepared(k)
    if reason is not None or k > deepest:
        skipped.append(f"layer {k} skipped: {reason or 'a previous layer is not prepared'}")
        continue
    rust_layer = run("1719,12515,369", layers=k + 1)
    assert len(rust_layer) == 3
    compare_with_oracle(f"layer{k}", rust_layer, root / f"data/golden_sky_layer{k}.safetensors")
    print(f"Rust matches the transformers oracle for layer {k} at all 3 positions")
    checked.append(k)
print("layers checked end to end with the CLI:", checked)
if deepest < 39:
    print(f"layers {deepest + 1}..39 not prepared: not checked")
for message in skipped:
    print(message)

# --- The model head: final mixer + lm_head, next token of "the sky is" ---------
# Needs all 40 layers (the CLI runs them: ~20 s) and the head data of
# tools/prepare_head.py. The golden hidden/logits come from the same oracle run.
head_golden = root / "data/golden_sky_head.safetensors"
head_cache = [root / f"data/cache/{n}.safetensors" for n in ("head", "lm_head")]
if deepest < 39:
    print("head skipped: layers 0..39 are not all prepared")
elif not head_golden.exists() or not all(p.exists() for p in head_cache):
    print("head skipped: the head data is missing (run tools/prepare_head.py)")
else:
    golden = read_safetensors(head_golden)
    rust_head = run("1719,12515,369", layers=40, head=True)
    assert len(rust_head) == 3
    for i, position in enumerate(rust_head):
        report(f"head hidden[{i}]", position["hidden"], golden["hidden"][i])
        report(f"head logits[{i}]", position["logits"], golden["logits"][i])
        report(f"head top_logits[{i}]", position["top_logits"], golden["top_logits"][i])
        assert position["top_ids"] == golden["top_ids"][i].tolist(), (i, position["top_ids"])
        assert position["next_token"] == golden["top_ids"][i][0]
    print("head top 10 ids match the oracle at all 3 positions")
    print("next token after 'the sky is':", rust_head[-1]["next_token"])
