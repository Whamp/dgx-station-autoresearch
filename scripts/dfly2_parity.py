#!/usr/bin/env python3
"""Compare a native DFly2 trace with Tencent AngelSpec on the installed GGUFs.

Run the ignored ds-engine real_dfly2_forward_trace or
rig_dfly2_target_capture_trace test first with DFLY2_PARITY_DIR set to the trace
directory. Put the AngelSpec checkout on PYTHONPATH. This oracle requires
PyTorch, NumPy and the llama.cpp gguf Python package.
"""

import argparse
import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import numpy as np
import torch
import torch.nn.functional as F
from angelspec.models.draft import dsv41_attentive_correction, dsv41_mla
from angelspec.models.draft.dflash import (
    DFlashDecoderLayer,
    DFlashRMSNorm,
    HiddenStatesCorrection,
    MTPFusion,
)
from angelspec.models.draft.dsv41_attentive_correction import DSV41AttentiveCorrection
from angelspec.models.draft.dsv41_mhc import hc_post, hc_pre
from angelspec.models.draft.dsv41_mla import DSV41DraftAttention, apply_rope
from angelspec.models.draft.mtp import Hy3MoE
from torch import nn

TARGET = Path("models/deepseek-4.1-flash-1017")
DRAFT = Path("models/deepseek-4.1-flash-dfly2")
GGUF = DRAFT / "DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf"
B = 6
D = 5120
K = 512
CONTEXT = 640
ANCHOR = 397
POSITION = 16_384
MASK = 128_799
EPSILON = 1e-20
SAME_INPUT_TOLERANCE = 0.0025
FULL_CHAIN_TOLERANCE = 0.03


class DraftWeights:
    """Read only the addressed tensors or routed experts from the mapped GGUF."""

    def __init__(self, device: torch.device):
        self.device = device
        self.reader = gguf.GGUFReader(GGUF)
        self.tensors = {weight.name: weight for weight in self.reader.tensors}

    def tensor(self, name, expert=None):
        weight = self.tensors[name]
        raw = weight.data if expert is None else weight.data[expert]
        return torch.from_numpy(gguf.dequantize(raw, weight.tensor_type).copy()).to(
            device=self.device, dtype=torch.float32
        )


class TargetWeights:
    """Read the shared embedding and LM projection from the target's Maya pack."""

    def __init__(self, device: torch.device):
        self.device = device
        self.files = {}
        self.tensors = {}
        wanted = {"embed.weight", "head.weight"}
        with (TARGET / "maya-ds4/tensors.txt").open() as manifest:
            for line in manifest:
                fields = line.split()
                if fields[0] == "file":
                    self.files[fields[1]] = TARGET / fields[2]
                elif fields[0] == "t" and fields[1] in wanted:
                    self.tensors[fields[1]] = fields[2:]
        self.head = self.rows("head.weight", slice(None))

    def rows(self, name, rows):
        dtype, shard, offset, length, height, columns = self.tensors[name]
        height = int(height)
        data = np.memmap(
            self.files[shard],
            dtype=np.uint8,
            mode="r",
            offset=int(offset),
            shape=(height, int(length) // height),
        )
        weight = gguf.dequantize(data[rows], gguf.GGMLQuantizationType[dtype])
        assert weight.shape[-1] == int(columns)
        return torch.from_numpy(weight).to(self.device)

    def embed(self, token):
        return self.rows("embed.weight", [token]).to(torch.bfloat16)[0]


class Linear(nn.Linear):
    """Keep dequantized weights and dot products in FP32."""

    def __init__(self, weight: torch.Tensor):
        super().__init__(weight.shape[1], weight.shape[0], bias=False, device="meta")
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input.float(), self.weight).to(input.dtype)


class Norm(DFlashRMSNorm):
    """Preserve the GGUF's FP32 norm weights and the BF16 activation boundary."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states).to(hidden_states.dtype)


def grouped_output(
    out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    wo_a: nn.Linear,
    wo_b: nn.Linear,
    n_groups: int,
) -> torch.Tensor:
    """AngelSpec grouped output with the GGUF projection's FP32 dot products."""
    batch, length = out.shape[:2]
    rotated = apply_rope(out, cos.unsqueeze(2), sin.unsqueeze(2), inverse=True)
    weight = wo_a.weight.view(n_groups, wo_a.weight.shape[0] // n_groups, -1)
    grouped = rotated.view(batch, length, n_groups, -1).float()
    return wo_b(
        torch.einsum("blgd,grd->blgr", grouped, weight).flatten(2).to(out.dtype)
    )


def install_projection(module, name, weights, tensor):
    setattr(module, name, Linear(weights.tensor(tensor + ".weight")))


def install_norm(module, name, weights, tensor):
    norm = getattr(module, name)
    norm.weight = nn.Parameter(weights.tensor(tensor + ".weight"), requires_grad=False)


def install_attention(module, prefix, weights, correction=False):
    projections = {
        "q_in" if correction else "wq_a": "q_a",
        "wq_b": "q_b",
        "kv_in" if correction else "wkv": "kv",
        "wo_a": "output_a",
        "wo_b": "output_b",
    }
    for name, key in projections.items():
        install_projection(module, name, weights, f"{prefix}.attn_{key}")
    install_norm(module, "q_norm", weights, f"{prefix}.attn_q_a_norm")
    install_norm(module, "kv_norm", weights, f"{prefix}.attn_kv_a_norm")
    module.attn_sink = nn.Parameter(weights.tensor(f"{prefix}.attn_sinks.weight"))
    if correction:
        install_projection(module, "block_gate", weights, "corr.block_gate")
        for name, key in (
            ("block_sink", "block_sinks"),
            ("block_rel_bias", "block_rel_bias"),
            ("block_gate_bias", "block_gate_bias"),
        ):
            setattr(module, name, nn.Parameter(weights.tensor(f"corr.{key}.weight")))
    return module


class Experts:
    def __init__(self, weights, name):
        self.weights = weights
        self.name = name

    def __getitem__(self, index):
        # E2M1 values times a power of two are exactly representable as BF16.
        return self.weights.tensor(self.name, expert=index).T.to(torch.bfloat16)


class Moe(nn.Module):
    def __init__(self, weights, prefix):
        super().__init__()
        self.router = SimpleNamespace(
            gate=Linear(weights.tensor(f"{prefix}.ffn_gate_inp.weight"))
        )
        self.expert_bias = weights.tensor(f"{prefix}.exp_probs_b.bias")
        self.experts_gate_proj = SimpleNamespace(
            weight=Experts(weights, f"{prefix}.ffn_gate_exps.weight")
        )
        self.experts_up_proj = SimpleNamespace(
            weight=Experts(weights, f"{prefix}.ffn_up_exps.weight")
        )
        self.experts_down_proj = SimpleNamespace(
            weight=Experts(weights, f"{prefix}.ffn_down_exps.weight")
        )
        self.score_func = "sqrtsoftplus"
        self.top_k = 3
        self.route_norm = True
        self.router_scaling_factor = 1.5
        self.swiglu_limit = 10.0
        self.num_experts = 128
        self.act_fn = F.silu
        self.aux_free_bias_update = False
        self.routed_expert_down_proj = None
        self.routed_expert_up_proj = None
        self.combine_output_norm = None
        self.shared_expert_gate = None
        self.gate = Linear(weights.tensor(f"{prefix}.ffn_gate_shexp.weight"))
        self.up = Linear(weights.tensor(f"{prefix}.ffn_up_shexp.weight"))
        self.down = Linear(weights.tensor(f"{prefix}.ffn_down_shexp.weight"))

    def shared_mlp(self, x):
        g = self.gate(x).clamp(max=self.swiglu_limit)
        u = self.up(x).clamp(-self.swiglu_limit, self.swiglu_limit)
        return self.down(F.silu(g) * u)

    _routed_reference = Hy3MoE._routed_reference
    forward = Hy3MoE.forward


def norm(weights, name):
    module = Norm(D, EPSILON)
    module.weight = nn.Parameter(weights.tensor(name))
    return module


class Layer(nn.Module):
    """Instantiate the reference single-pass decoder against the mapped weights."""

    def __init__(self, index, config, weights):
        super().__init__()
        prefix = f"blk.{index}"
        with torch.device("meta"):
            self.self_attn = DSV41DraftAttention(config)
        install_attention(self.self_attn, prefix, weights)
        self.mlp = Moe(weights, prefix).eval()
        self.input_layernorm = norm(weights, f"{prefix}.attn_norm.weight")
        self.post_attention_layernorm = norm(weights, f"{prefix}.ffn_norm.weight")
        self.hc_mult = 4
        self.hc_sinkhorn_iters = 20
        self.hc_eps = 1e-6
        self.hc_norm_eps = EPSILON
        for kind in ("attn", "ffn"):
            for name in ("fn", "scale", "base"):
                attribute = f"hc_{kind}_{name}"
                setattr(self, attribute, weights.tensor(f"{prefix}.{attribute}.weight"))

    _hc_mixes = DFlashDecoderLayer._hc_mixes
    forward = DFlashDecoderLayer.forward


def read_bf16(path):
    return torch.from_numpy(np.fromfile(path, dtype="<u2")).view(torch.bfloat16)


def rrmse(got, want):
    difference = got.float() - want.float()
    return (difference.square().mean() / want.float().square().mean()).sqrt().item()


def compare_backbone_operations(layer, positions, indices, context, native, check):
    """Check layer 0 operations using their captured native inputs."""
    attention = layer.self_attn
    collapsed = native("fusion", (1, B, D))
    norm = native("blk.0.attn_norm", (1, B, D))
    check("blk.0.attn_norm", layer.input_layernorm(collapsed))
    check(
        "blk.0.qkv_low", torch.cat((attention.wq_a(norm), attention.wkv(norm)), dim=-1)
    )
    low = native("blk.0.qkv_low", (1, B, 1280 + K))
    check("blk.0.q_norm", attention.q_norm(low[..., :1280]))
    q_norm = native("blk.0.q_norm", (1, B, 1280))
    rope = attention._rope(positions)
    query = attention.wq_b(q_norm).reshape(1, B, 64, K)
    check("blk.0.query", apply_rope(query, *(part.unsqueeze(2) for part in rope)))
    kv = apply_rope(attention.kv_norm(low[..., 1280:]), *rope)
    check("blk.0.kv", torch.cat((context, kv), dim=1), valid_rows=indices[:, 0, :] >= 0)
    check(
        "blk.0.attention_read",
        attention._attend_sparse(
            native("blk.0.query", (1, B, 64, K)),
            native("blk.0.kv", (1, CONTEXT + B, K)),
            indices,
        ),
    )
    readout = native("blk.0.attention_read", (1, B, 64, K))
    check("blk.0.attention", attention._output(readout, *rope))

    residual = collapsed.unsqueeze(2).repeat(1, 1, 4, 1)
    pre, post, combine = layer._hc_mixes(residual, "attn")
    mixed = native("blk.0.attn_mixed", (1, B, 4, D))
    check(
        "blk.0.attn_mixed",
        hc_post(native("blk.0.attention", (1, B, D)), residual, post, combine),
    )
    check("blk.0.ffn_norm", layer.post_attention_layernorm(hc_pre(mixed, pre)))
    check("blk.0.moe", layer.mlp(native("blk.0.ffn_norm", (1, B, D))))
    pre, post, combine = layer._hc_mixes(mixed, "ffn")
    check(
        "blk.0.residual", hc_post(native("blk.0.moe", (1, B, D)), mixed, post, combine)
    )
    check("blk.0", hc_pre(native("blk.0.residual", (1, B, 4, D)), pre))


def run(trace: Path, device: torch.device | None = None) -> None:
    if device is None:
        device = torch.device("cpu")
    torch.set_num_threads(min(12, os.cpu_count() or 1))
    torch.set_float32_matmul_precision("highest")
    os.environ["ANGELSPEC_MTP_MOE_REFERENCE"] = "1"
    # Use the reference's attention and masking with FP32 dequantized projections.
    with (
        patch.object(dsv41_mla, "grouped_output", grouped_output),
        patch.object(dsv41_attentive_correction, "grouped_output", grouped_output),
    ):
        compare_draft_trace(trace, device)


def compare_draft_trace(trace: Path, device: torch.device) -> None:
    failures = []
    target_trace = (trace / "context.0.i32").exists()

    def native(name, shape):
        return read_bf16(trace / f"{name}.bf16").reshape(shape).to(device)

    def compare(
        name,
        expected,
        *,
        scope="full-chain",
        tolerance=FULL_CHAIN_TOLERANCE,
        valid_rows=None,
    ):
        actual = native(name, expected.shape)
        if valid_rows is not None:
            actual, expected = actual[valid_rows], expected[valid_rows]
        error = rrmse(actual, expected)
        print(f"{name:22s} {scope} relative RMS {error:.8f}", flush=True)
        if not error < tolerance:
            failures.append(
                f"{name} {scope} relative RMS {error:.8f} exceeds {tolerance}"
            )

    compare_same_input = partial(
        compare, scope="same-input", tolerance=SAME_INPUT_TOLERANCE
    )

    weights = DraftWeights(device)
    target = TargetWeights(device)
    config = SimpleNamespace(
        hidden_size=D,
        rms_norm_eps=EPSILON,
        num_attention_heads=64,
        head_dim=K,
        qk_rope_head_dim=64,
        o_groups=8,
        o_lora_rank=1024,
        q_lora_rank=1280,
        rope_theta=160_000.0,
        original_seq_len=65_536,
        rope_factor=16,
        beta_fast=32,
        beta_slow=1,
        dsa_backend="torch",
        attentive_correction_block_keys=True,
        attentive_correction_block_mode="gated",
        attentive_correction_block_kv_in="hidden_embed",
    )
    anchor_path = trace / "anchor.json"
    anchor_data = (
        json.loads(anchor_path.read_text())
        if anchor_path.exists()
        else {
            "token": ANCHOR,
            "position": POSITION,
        }
    )
    position = anchor_data["position"]
    positions = torch.arange(position, position + B, device=device).view(1, B)

    def context_indices(index):
        path = trace / f"context.{index}.i32"
        earlier = (
            torch.from_numpy(np.fromfile(path, dtype="<i4"))
            if path.exists()
            else torch.arange(CONTEXT, dtype=torch.int32)
        )
        block = torch.arange(CONTEXT, CONTEXT + B, dtype=torch.int32)
        return torch.cat((earlier, block)).expand(1, B, -1).to(device)

    indices = [context_indices(index) for index in range(3)]
    contexts = [
        read_bf16(trace / f"context.{index}.bf16").reshape(1, CONTEXT, K).to(device)
        for index in range(3)
    ]
    with torch.device("meta"):
        fusion = MTPFusion(D, "slot0", EPSILON)
    fusion.enorm = norm(weights, "fusion.enorm.weight")
    fusion.hnorm = norm(weights, "fusion.hnorm.weight")
    install_projection(fusion, "eh_proj", weights, "fusion.eh_proj")
    fusion.gate = nn.Parameter(weights.tensor("fusion.gate.weight"))
    anchor = target.embed(anchor_data["token"])
    masks = target.embed(MASK).expand(B - 1, D)
    embedded = torch.cat((anchor.unsqueeze(0), masks)).view(1, B, D)
    last_hidden = read_bf16(trace / "target-hidden.bf16").to(device)
    collapsed = embedded + fusion(anchor, last_hidden, B)
    residual = collapsed.unsqueeze(2).repeat(1, 1, 4, 1)
    compare("fusion", collapsed)
    for index, context in enumerate(contexts):
        layer = Layer(index, config, weights)
        if index == 0:
            compare_backbone_operations(
                layer,
                positions,
                indices[index],
                context,
                native,
                compare_same_input,
            )
        residual, collapsed = layer(
            residual,
            None,
            positions,
            None,
            sparse_kv_indices=indices[index],
            context_latent=context,
            collapsed=collapsed,
        )
        compare(f"blk.{index}", collapsed)
        del layer
    hidden = norm(weights, "output_norm.weight")(collapsed)
    compare("output_norm", hidden)

    with torch.device("meta"):
        attention = DSV41AttentiveCorrection(config)
        correction = HiddenStatesCorrection(D, D, D, EPSILON, attention)
    install_attention(attention, "corr", weights, correction=True)
    correction.hidden_norm = norm(weights, "corr.hidden_norm.weight")
    correction.embed_norm = norm(weights, "corr.embed_norm.weight")
    for name in ("gate", "up", "down"):
        install_projection(correction, f"{name}_proj", weights, f"corr.ffn_{name}")
    prefix = [anchor, anchor]
    logits = np.fromfile(trace / "logits.f32", dtype="<f4").reshape(B - 1, -1)
    cuda_tokens = json.loads((trace / "tokens.json").read_text())
    if len(cuda_tokens) != B - 1:
        raise SystemExit(f"Expected {B - 1} native proposals, got {len(cuda_tokens)}")
    native_hidden = native("output_norm", hidden.shape)
    for slot in range(1, B):
        # Earlier slots reuse the same previous embeddings. Reference attention
        # masks the future and uses relative offsets from the anchor slot.
        prev = torch.stack(prefix).unsqueeze(0)
        context = {
            "position_ids": positions[:, : slot + 1],
            "latent": contexts[-1],
            "indices": indices[-1][:, : slot + 1, :CONTEXT].contiguous(),
            "block_size": slot + 1,
        }
        corrected = correction(hidden[:, : slot + 1], prev, context=context)[:, -1]
        same_input = correction(native_hidden[:, : slot + 1], prev, context=context)[
            :, -1
        ]
        if target_trace:
            # This replay covers the entire correction graph on real activations.
            # Apply the established same-input correction gate on the synthetic fixture.
            compare(f"corr.{slot}", same_input, scope="same-input correction chain")
        else:
            compare_same_input(f"corr.{slot}", same_input)
        compare(f"corr.{slot}", corrected)
        reference_logits = F.linear(corrected.float(), target.head).flatten()
        cuda_logits = torch.from_numpy(logits[slot - 1]).to(device)
        error = rrmse(cuda_logits, reference_logits)
        best = reference_logits.topk(5)
        cuda_best = cuda_logits.topk(5)
        print(
            f"logits.{slot} relative RMS {error:.8f} "
            f"Python top5={list(zip(best.indices.tolist(), best.values.tolist()))} "
            f"CUDA top5={list(zip(cuda_best.indices.tolist(), cuda_best.values.tolist()))}",
            flush=True,
        )
        token = best.indices[0].item()
        native_argmax = cuda_best.indices[0].item()
        proposal = cuda_tokens[slot - 1]
        if (
            not error < FULL_CHAIN_TOLERANCE
            or token != native_argmax
            or token != proposal
        ):
            failures.append(
                f"logits.{slot} relative RMS {error:.8f}, "
                f"argmax CUDA={native_argmax} Python={token}, native proposal={proposal}"
            )
        prefix.append(target.embed(token))
    if failures:
        raise SystemExit("DFly2 parity failed\n" + "\n".join(failures))
    checked = (
        "layer-0 operations"
        if target_trace
        else "layer-0 operations and synthetic correction steps"
    )
    print(
        f"PASS: {checked} same-input RMS < 0.25%, full-chain RMS < 3.0%, and all five argmax tokens agree"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    args = parser.parse_args()
    with torch.no_grad():
        run(args.trace, args.device)
