#!/bin/sh
# Regenerates the layer 1 extracts in data/cache/ (not versioned: the GitHub LFS
# quota is 1 GB). Network access goes only through tools/extract.py.
# Usage: tools/fetch_layer1.sh [weights|ngram|experts]   (default: all three)
# The row and expert lists below are those of the sequence [1719, 12515, 369],
# as printed by `tools/reference.py --layers 2 --print-ngram-specs` and by the
# refusal message of the oracle (see README.md).
set -eu
cd "$(dirname "$0")/.."
PY=tools/.venv/bin/python
P=model.language_model.layers.1.
mkdir -p data/cache
what=${1:-all}

if [ "$what" = all ] || [ "$what" = weights ]; then
  # Every layer 1 tensor except the routed experts and the n-gram table shards.
  # layer_multipliers, ngram_heads_offsets and ngram_heads_vocab_sizes are I64.
  $PY -I tools/extract.py data/cache/layer1.safetensors \
    ${P}attn_hyper_connection.block_inject_weight.weight \
    ${P}attn_hyper_connection.hc_norm.weight \
    ${P}attn_hyper_connection.input_mix_weight_down.weight \
    ${P}attn_hyper_connection.input_mix_weight_up.weight \
    ${P}linear_attn.A_log \
    ${P}linear_attn.conv1d.weight \
    ${P}linear_attn.dt_bias \
    ${P}linear_attn.in_proj_a.weight \
    ${P}linear_attn.in_proj_b.weight \
    ${P}linear_attn.in_proj_qkv.weight \
    ${P}linear_attn.in_proj_z.weight \
    ${P}linear_attn.norm.weight \
    ${P}linear_attn.out_proj.weight \
    ${P}mlp.gate.weight \
    ${P}mlp.shared_expert.down_proj.weight \
    ${P}mlp.shared_expert.gate_proj.weight \
    ${P}mlp.shared_expert.up_proj.weight \
    ${P}mlp.shared_expert_gate.weight \
    ${P}mlp_hyper_connection.block_inject_weight.weight \
    ${P}mlp_hyper_connection.hc_norm.weight \
    ${P}mlp_hyper_connection.input_mix_weight_down.weight \
    ${P}mlp_hyper_connection.input_mix_weight_up.weight \
    ${P}ple.conv1d.weight \
    ${P}ple.key_proj.weight \
    ${P}ple.norm_conv.weight \
    ${P}ple.norm_key.weight \
    ${P}ple.norm_query.weight \
    ${P}ple.ple_embedding.layer_multipliers \
    ${P}ple.ple_embedding.ngram_heads_offsets \
    ${P}ple.ple_embedding.ngram_heads_vocab_sizes \
    ${P}ple.value_proj.weight
fi

if [ "$what" = all ] || [ "$what" = ngram ]; then
  $PY -I tools/extract.py data/cache/ngram_layer1.safetensors \
    ${P}ple.ple_embedding.ngram_embedding.shard_0.weight=282953 \
    ${P}ple.ple_embedding.ngram_embedding.shard_5.weight=741641,762945 \
    ${P}ple.ple_embedding.ngram_embedding.shard_9.weight=522727 \
    ${P}ple.ple_embedding.ngram_embedding.shard_10.weight=855409 \
    ${P}ple.ple_embedding.ngram_embedding.shard_13.weight=127550 \
    ${P}ple.ple_embedding.ngram_embedding.shard_16.weight=865458 \
    ${P}ple.ple_embedding.ngram_embedding.shard_18.weight=309436,711371 \
    ${P}ple.ple_embedding.ngram_embedding.shard_27.weight=490650 \
    ${P}ple.ple_embedding.ngram_embedding.shard_30.weight=630350,735083 \
    ${P}ple.ple_embedding.ngram_embedding.shard_36.weight=314694 \
    ${P}ple.ple_embedding.ngram_embedding.shard_37.weight=999626 \
    ${P}ple.ple_embedding.ngram_embedding.shard_38.weight=419828 \
    ${P}ple.ple_embedding.ngram_embedding.shard_40.weight=1014662 \
    ${P}ple.ple_embedding.ngram_embedding.shard_43.weight=255930 \
    ${P}ple.ple_embedding.ngram_embedding.shard_46.weight=181814 \
    ${P}ple.ple_embedding.ngram_embedding.shard_52.weight=770702 \
    ${P}ple.ple_embedding.ngram_embedding.shard_53.weight=261777 \
    ${P}ple.ple_embedding.ngram_embedding.shard_54.weight=849103 \
    ${P}ple.ple_embedding.ngram_embedding.shard_56.weight=211286 \
    ${P}ple.ple_embedding.ngram_embedding.shard_57.weight=1181252 \
    ${P}ple.ple_embedding.ngram_embedding.shard_61.weight=969563 \
    ${P}ple.ple_embedding.ngram_embedding.shard_65.weight=332861 \
    ${P}ple.ple_embedding.ngram_embedding.shard_66.weight=962020 \
    ${P}ple.ple_embedding.ngram_embedding.shard_68.weight=157753 \
    ${P}ple.ple_embedding.ngram_embedding.shard_74.weight=208355 \
    ${P}ple.ple_embedding.ngram_embedding.shard_77.weight=533126 \
    ${P}ple.ple_embedding.ngram_embedding.shard_78.weight=254743 \
    ${P}ple.ple_embedding.ngram_embedding.shard_84.weight=1025048,1191228 \
    ${P}ple.ple_embedding.ngram_embedding.shard_85.weight=141420 \
    ${P}ple.ple_embedding.ngram_embedding.shard_91.weight=879556 \
    ${P}ple.ple_embedding.ngram_embedding.shard_95.weight=115184,226983 \
    ${P}ple.ple_embedding.ngram_embedding.shard_98.weight=1076074 \
    ${P}ple.ple_embedding.ngram_embedding.shard_102.weight=1096738 \
    ${P}ple.ple_embedding.ngram_embedding.shard_103.weight=464419 \
    ${P}ple.ple_embedding.ngram_embedding.shard_104.weight=375133 \
    ${P}ple.ple_embedding.ngram_embedding.shard_109.weight=413973,1005035 \
    ${P}ple.ple_embedding.ngram_embedding.shard_114.weight=797774 \
    ${P}ple.ple_embedding.ngram_embedding.shard_116.weight=632791 \
    ${P}ple.ple_embedding.ngram_embedding.shard_119.weight=1075870 \
    ${P}ple.ple_embedding.ngram_embedding.shard_123.weight=184683,1179387 \
    ${P}ple.ple_embedding.ngram_embedding.shard_127.weight=381044
fi

if [ "$what" = all ] || [ "$what" = experts ]; then
  # IDs: the experts chosen by layer 1 for [1719, 12515, 369]; to learn them run
  # `tools/reference.py --tokens 1719,12515,369 --layers 2` without this file (it prints them).
  $PY -I tools/extract.py data/cache/experts_layer1.safetensors \
    ${P}mlp.experts.gate_up_proj=21,50,53,57,59,63,65,84,96,119,136,154,190,197,202,211,227,235,240,248,249 \
    ${P}mlp.experts.down_proj=21,50,53,57,59,63,65,84,96,119,136,154,190,197,202,211,227,235,240,248,249
fi
