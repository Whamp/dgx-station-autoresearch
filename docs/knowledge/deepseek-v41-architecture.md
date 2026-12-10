# DeepSeek-V4.1-Flash-1017: the shape that matters

Source of truth: the linked checkpoint's `maya-ds4/ds4.txt` metadata, read by
`ModelConfig::load_from_dir`, and the compile-time mirror `mod ds41`, both in
`crates/ds-config/src/lib.rs`. The `loads_real_maya_deepseek_v41_config` test
checks the mirror against the real metadata when
`models/deepseek-4.1-flash-1017` resolves.

Checkpoints: Project Maya GGUFs, not the upstream FP8 safetensors release.
`Mix-128G` is five GGUF shards (107 GiB) and `Maya-S` is 166 GiB. Each tensor
keeps the quant type recorded in its GGUF header. See the
[checkpoint table](../../AGENTS.md#deepseek-v41-flash-1017-ggufs) for the types. The
DSpark draft weights (`dspark.bin`) use MXFP4 and Q8_0.

## Backbone

| Field | Value |
| --- | --- |
| `vocab_size` | 129,280 |
| `hidden_size` | 5,120 |
| `moe_intermediate_size` | 2,304 |
| `num_hidden_layers` | 40 (plus 3 MTP layers) |
| `num_attention_heads` / `num_key_value_heads` | 64 / **1** |
| `head_dim` / `qk_rope_head_dim` | 512 / 64 |
| `q_lora_rank` / `o_lora_rank` / `o_groups` | 1,280 / 1,024 / 8 |
| `n_routed_experts` / `n_shared_experts` / `num_experts_per_tok` | 384 / 1 / 6 |
| `scoring_func` | `sqrtsoftplus` |
| `routed_scaling_factor` | 1.5 |
| `swiglu_limit` / `rms_norm_eps` | 10.0 / 1e-20 |
| `sliding_window` | 128 |
| `max_position_embeddings` | **1,048,576** |

## The single most consequential fact: KV lives in 4 layers

`kv_source_layer_ids = [2, 8, 14, 20]`, `num_key_value_heads = 1`,
`head_dim = 512`. Every one of the 40 layers attends against KV stored by those four
source layers, and the sliding window (128 tokens, ring capacity
`WINDOW_RING_CAP = 256`) is kept separately per layer.

Consequence: the whole 40-layer model caches **~0.87 GiB per 1,048,576-token
request** in the reference's packed FP4 format (890 bytes per token; arithmetic in
[memory-and-expert-residency.md](memory-and-expert-residency.md)), or ~3.12 GiB with
unrounded BF16 rows. That is well over an order of magnitude below a KV-per-layer
layout and it is the reason four 1M-token slots fit in 3.48 GiB on this rig. Any change that makes
KV per-layer again would end the serving contract on this box.

`compress_ratios` in the checkpoint metadata is `2` for layers 2..19 and `1` for
layers 20..39, which is what produces `compress_max_lens = [524288, 524288, 524288,
1048576]` in `ScratchBuffers::alloc`.

## Engram: n-gram memory on NVMe and host RAM

`engram_layer_ids = [1, 14]`, `engram_num_embeddings = [384,006,168, 384,016,682]`,
`engram_max_ngram_size = 4`, `engram_vocab_size = 16,000,000`,
`engram_n_heads = 8`, `engram_head_dim = 256`, `engram_compressed_vocab_size =
99,092`, giving `ENGRAM_HASH_COLS = (4-1) * 8 = 24` gathered rows per token.

The hashing must be bit-exact or the model produces garbage:
`ENGRAM_MULTIPLIERS` in `crates/ds-engram/src/lib.rs` are hardcoded 64-bit values
reverse-engineered from the reference `engram.py`
(`np.random.default_rng(10007 * layer_id)`). There is no way to re-derive them
cheaply — treat them as checkpoint data.

The checkpoint ships Engram as 151 GiB of Q6_K tables on NVMe. On Gargantua, the
Engram worker hashes n-grams and gathers 24 × 256 BF16 elements per token from
the Q6_K tables. It writes to mapped pinned DDR4 and publishes a
system-scope epoch. The GPU stage waits for that epoch with
`ds_wait_uva_flag_u32` before reading the embeddings over PCIe.

Measured on Maya-S (2026-12-09): a page-cache-cold 22K prefill reads about
3.2 GB from NVMe for Engram, but the worker stays ahead of GPU 0, which waits
only 36 ms in total. The Engram cost on the critical path is the `wkv`
projection on the GPU (4.6 ms per 1,024-row segment after `868fc32`). See
[the Engram profile](../../evals/agent_coding/results.md).

## DSpark-5: lossless greedy speculation

`num_nextn_predict_layers = 3` (`[37, 38, 39]`), `dspark_block_size = 5`,
`dspark_markov_rank = 256`, `dspark_n_routed_experts = 128`,
`dspark_num_experts_per_tok = 3`, `dspark_noise_token_id = 128,799`.

Engine shape: a B=5 draft graph proposes 5 tokens, a B=6 causal verify graph scores
them. Acceptance depends on the workload; see the current receipts. It is
**lossless** — the target model verifies every token, so the output distribution is the target's, not a compromise. That is
what makes speculation legal under the no-quality-loss rule, and it is also why
pruning the draft (an upstream experiment on the Markov head) would be legal:
a worse draft only changes the acceptance rate.

## HC and the indexer

`hc_mult = 4`, `hc_sinkhorn_iters = 20`, `hc_eps = 1e-6`, `MIX_HC = 24` mixing
columns. The activation is `sqrtsoftplus`: `sqrt(max(x,0) + log(1 + exp(-|x|)))`,
computed in a numerically stable form in `ds_moe.cu` as `sqrt_softplus`.

The indexer is a sparse-attention selector: `index_source_layer_ids` (8 layers),
`index_n_heads = 32`, `index_head_dim = 128`, `index_topk = 512`, plus
`candidate_source_layer_id = 20`, `candidate_topk_blocks = 2048`,
`candidate_block_size = 8`. `ds_attention.cu` consumes the resulting topk in the
`ds_sparse_mla_attn_*` kernels.

## Prompt format is native

`crates/ds-frontend/src/template.rs` writes DeepSeek-V4.1 prompt tokens directly
into a `ds_arena::ArenaString`. There is no Jinja interpreter and there should not
be one — the model-specific tokens are `BOS 0`, `EOS 1`, `PAD 2`,
`SYSTEM 128,799`, `USER 128,803`, `ASSISTANT 128,804`, `THINK_START 128,821`,
`THINK_END 128,822`, `DSML 128,825`, `IMAGE 129,264`.

Note that `resolve_v41_reasoning_effort` emits DeepSeek-V4.1's official numeric
`Reasoning Effort: {1..100}` system directive. DeepSeek's `encoding.py` defines
`low=50`, `high=75` and `max=100`; the other names follow Project Maya's chat
template so both servers render the same line: `minimal=50`, `medium=75`,
`high/default=75`, `xhigh=100`, `none/off/0=chat`. Before 2026-12-10 this engine
used `minimal=25`, `medium=65` and `xhigh=90`, so Pi sessions at `medium`
reasoned less here than on Maya. The line goes in `<｜System｜>` at index 0. Text you see in a client's
system prompt may come from this file.

The model sometimes writes a tool call as plain text instead of a `<｜DSML｜ calls>`
block, in made-up formats such as `<read>\n<path>…</path>\n</read>`. The rendered
prompt matches the checkpoint's own template, and Project Maya shows the same
slips on the same prompt tokens, so the prompt does not cause them. The output
parser (`crates/ds-frontend/src/tool_recovery.rs`) turns such text into function
calls only when the opening tag is alone on a line outside a code fence in
visible text, names a declared tool, is closed, ends the reply (only stray tag
lines may follow), and its arguments fit the tool's schema. Text from such a line
is held back until the reply ends, then sent as calls or as the original text,
never both (`specs/DsmlParser.tla`, `HeldTextNotDuplicated`).
