# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HF -> Megatron weight mapping for the EAGLE3 draft (Step 6).

Ported from the reference megatron-eagle draft_utils._map_hf_to_megatron_eagle,
adapted to MegatronEagle3DraftModel's key layout. The draft ckpt is HF-style
(midlayer.self_attn.q_proj / gate_proj / ...); Megatron fuses q/k/v into one
per-group-interleaved linear_qkv and gate/up into one linear_fc1, and shards
column/row-parallel weights across the TP group.

Divergence from the reference: our t2d/d2t are TOP-LEVEL buffers (the patch reads
draft.t2d), not eagle_module.d2t -- both are mapped here, unsharded.
"""

import logging
import os
import re

import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Draft TP group for the current load. Module-level so the many small shard helpers
# don't each need it threaded through; set by load_megatron_draft_weights, reset after.
_ACTIVE_TP_GROUP = None


def _tp_rank_world():
    """(rank, world) of the active draft TP group -> the global TP group if unset."""
    g = _ACTIVE_TP_GROUP
    if g is not None:
        return g.rank(), g.size()
    from megatron.core import parallel_state as mpu
    return mpu.get_tensor_model_parallel_rank(), mpu.get_tensor_model_parallel_world_size()


def _shard_tp_weight(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    """Chunk ``tensor`` along ``dim`` and keep this TP rank's slice."""
    rank, world = _tp_rank_world()
    if world == 1:
        return tensor
    return torch.chunk(tensor, world, dim=dim)[rank].contiguous()


def _fuse_qkv_for_megatron(q, k, v, num_heads, num_groups, head_dim) -> torch.Tensor:
    """Fuse separate q/k/v into Megatron's per-query-group interleaved linear_qkv.

    Megatron reads linear_qkv as [ng, (np//ng + 2)*hd, in] per group, so rows must
    be interleaved [q_grp0, k0, v0, q_grp1, k1, v1, ...]. A flat cat([q,k,v]) is WRONG
    under GQA (loads silently, corrupts attention). Returns FULL (unsharded) weight.
    in_dim is preserved as-is (here it is 2H for the EAGLE3 layer-0 qkv).
    """
    if num_heads % num_groups != 0:
        raise RuntimeError(f"[eagle] heads={num_heads} not divisible by groups={num_groups}")
    r = num_heads // num_groups
    in_dim = q.shape[1]
    q_g = q.reshape(num_groups, r * head_dim, in_dim)
    k_g = k.reshape(num_groups, head_dim, in_dim)
    v_g = v.reshape(num_groups, head_dim, in_dim)
    fused = torch.cat([q_g, k_g, v_g], dim=1)  # [ng, (r+2)*hd, in]
    return fused.reshape(num_groups * (r + 2) * head_dim, in_dim).contiguous()


def _fuse_and_shard_qkv(q, k, v, num_heads, num_groups, head_dim, target) -> torch.Tensor:
    """Interleave-fuse q/k/v then column-shard along dim 0 for this TP rank.

    The interleaved layout keeps whole groups contiguous, so the col-parallel shard is
    a plain chunk on dim 0 -- valid only when num_groups % TP == 0 (fail loudly else)."""
    _, world = _tp_rank_world()
    if world > 1 and num_groups % world != 0:
        raise RuntimeError(
            f"[eagle] num_query_groups={num_groups} not divisible by TP={world}; "
            "kv-head replication is not supported for the draft QKV fusion."
        )
    fused = _fuse_qkv_for_megatron(q, k, v, num_heads, num_groups, head_dim)
    fused = _shard_tp_weight(fused, dim=0)
    return fused.to(dtype=target.dtype) if target is not None else fused


def _shard_gate_up(gate: torch.Tensor, up: torch.Tensor, target) -> torch.Tensor:
    """Build this TP rank's linear_fc1 as [gate_local; up_local].

    Megatron's MLP applies ``torch.chunk(x, 2, dim=-1)`` to the LOCAL fc1 output when
    gated_linear_unit is set (see megatron/core/transformer/mlp.py), so each rank must
    hold its own slice of gate stacked on its own slice of up. Sharding a whole
    cat([gate, up]) block instead hands the low ranks nothing but gate rows and the high
    ranks nothing but up rows, so every rank computes silu(gate_a) * gate_b or
    silu(up_a) * up_b and the MLP is silently wrong. Mirrors the layout built by
    verl/models/mcore/loader.py::_broadcast_tp_shard_tensor_gate_up.
    """
    rank, world = _tp_rank_world()
    if world == 1:
        fused = torch.cat([gate, up], dim=0)
        return fused.to(dtype=target.dtype) if target is not None else fused
    if gate.shape[0] % world != 0:
        raise RuntimeError(f"[eagle] ffn_hidden_size={gate.shape[0]} not divisible by TP={world}")
    ffn_local = gate.shape[0] // world
    fused = torch.cat(
        [gate[rank * ffn_local:(rank + 1) * ffn_local], up[rank * ffn_local:(rank + 1) * ffn_local]],
        dim=0,
    ).contiguous()
    return fused.to(dtype=target.dtype) if target is not None else fused


_NO_TP_KEYS = {"eagle_module.fc.weight", "eagle_module.enorm.weight"}
_COL_PARALLEL_RE = re.compile(r"(self_attention\.linear_qkv|mlp\.linear_fc1|eagle_output_layer)\.weight$")
_ROW_PARALLEL_RE = re.compile(r"(self_attention\.linear_proj|mlp\.linear_fc2)\.weight$")


def _shard_for_tp(megatron_key: str, tensor: torch.Tensor, model_state: dict) -> torch.Tensor:
    """Shard a single already-fused weight by its role (col=dim0, row=dim1), else pass through."""
    target = model_state.get(megatron_key)
    if target is None or tensor.shape == target.shape or megatron_key in _NO_TP_KEYS:
        return tensor.to(dtype=target.dtype) if target is not None else tensor
    if _COL_PARALLEL_RE.search(megatron_key):
        return _shard_tp_weight(tensor, dim=0).to(dtype=target.dtype)
    if _ROW_PARALLEL_RE.search(megatron_key):
        return _shard_tp_weight(tensor, dim=1).to(dtype=target.dtype)
    return tensor


_L0 = "eagle_module.decoder.layers.0"  # draft is a single layer


def map_hf_to_megatron_draft(hf_state, model_state, num_heads, num_groups, head_dim) -> dict:
    """Map an HF EAGLE3 draft ckpt to MegatronEagle3DraftModel's state dict.

    HF layer-norm naming (per vLLM llama_eagle3): 
    input_layernorm normalizes the EMBEDDING -> our eagle_module.enorm; 
    hidden_norm normalizes the HIDDEN state -> the decoder layer-0 input_layernorm; 
    post_attention_layernorm -> pre_mlp_layernorm.
    q/k/v -> fused interleaved linear_qkv; 
    gate/up -> fused linear_fc1. 
    t2d/d2t are top-level buffers (unsharded). 
    embed_tokens is intentionally absent (injected + frozen from the policy).
    """
    mapped = {}
    for key, tensor in hf_state.items():
        if key == "fc.weight":
            mapped["eagle_module.fc.weight"] = _shard_for_tp("eagle_module.fc.weight", tensor, model_state)
        elif key == "norm.weight":
            mapped["eagle_module.decoder.final_layernorm.weight"] = tensor
        elif key in ("lm_head.weight", "eagle_output_layer.weight"):
            mk = "eagle_module.eagle_output_layer.weight"
            mapped[mk] = _shard_for_tp(mk, tensor, model_state)
        elif key in ("t2d", "d2t"):
            if key in model_state:
                mapped[key] = tensor  # top-level buffer, no shard
        elif key == "midlayer.input_layernorm.weight":
            mapped["eagle_module.enorm.weight"] = tensor            # normalizes EMBEDDING
        elif key in ("midlayer.hidden_norm.weight",):
            mapped[f"{_L0}.input_layernorm.weight"] = tensor        # normalizes HIDDEN
        elif key == "midlayer.post_attention_layernorm.weight":
            mapped[f"{_L0}.pre_mlp_layernorm.weight"] = tensor
        elif key == "midlayer.self_attn.o_proj.weight":
            mk = f"{_L0}.self_attention.linear_proj.weight"
            mapped[mk] = _shard_for_tp(mk, tensor, model_state)
        elif key == "midlayer.mlp.down_proj.weight":
            mk = f"{_L0}.mlp.linear_fc2.weight"
            mapped[mk] = _shard_for_tp(mk, tensor, model_state)
        # q/k/v and gate/up are fused after the loop (need all parts)

    # fuse q/k/v -> interleaved linear_qkv
    q = hf_state.get("midlayer.self_attn.q_proj.weight")
    k = hf_state.get("midlayer.self_attn.k_proj.weight")
    v = hf_state.get("midlayer.self_attn.v_proj.weight")
    if q is not None and k is not None and v is not None:
        mk = f"{_L0}.self_attention.linear_qkv.weight"
        target = model_state.get(mk)
        mapped[mk] = _fuse_and_shard_qkv(q, k, v, num_heads, num_groups, head_dim, target)
    elif any(x is not None for x in (q, k, v)):
        logger.warning("[eagle] incomplete q/k/v in draft ckpt; skipping linear_qkv")

    # fuse gate/up -> linear_fc1
    gate = hf_state.get("midlayer.mlp.gate_proj.weight")
    up = hf_state.get("midlayer.mlp.up_proj.weight")
    if gate is not None and up is not None:
        mk = f"{_L0}.mlp.linear_fc1.weight"
        target = model_state.get(mk)
        # Per-rank [gate_local; up_local]; do NOT cat([gate, up]) then chunk (see _shard_gate_up).
        mapped[mk] = _shard_gate_up(gate, up, target)
    elif gate is not None or up is not None:
        logger.warning("[eagle] incomplete gate/up in draft ckpt; skipping linear_fc1")

    return mapped


def _export_tp_world(group=None) -> int:
    """TP world size on the export path, where _ACTIVE_TP_GROUP is not set."""
    if group is not None:
        return group.size()
    from megatron.core import parallel_state as mpu

    return mpu.get_tensor_model_parallel_world_size()


def _gather_tp_weight(tensor: torch.Tensor, dim: int, group=None) -> torch.Tensor:
    """All-gather a TP-sharded weight along ``dim`` across the TP group."""
    if group is not None:
        world = group.size()
    else:
        from megatron.core import parallel_state as mpu
        world = mpu.get_tensor_model_parallel_world_size()
        group = mpu.get_tensor_model_parallel_group()

    if world == 1:
        return tensor

    # All-gather
    from megatron.core.parallel_state import get_tensor_model_parallel_rank
    gathered_list = [torch.empty_like(tensor) for _ in range(world)]
    torch.distributed.all_gather(gathered_list, tensor, group=group)

    # Concatenate along the split dimension
    return torch.cat(gathered_list, dim=dim).contiguous()


def _unfuse_qkv_from_megatron(fused_qkv: torch.Tensor, num_heads: int, num_groups: int, head_dim: int):
    """Unfuse Megatron's interleaved linear_qkv back to separate q/k/v weights.

    Inverse of _fuse_qkv_for_megatron. Returns (q, k, v) as separate tensors.
    """
    if num_heads % num_groups != 0:
        raise RuntimeError(f"[eagle] heads={num_heads} not divisible by groups={num_groups}")
    r = num_heads // num_groups
    in_dim = fused_qkv.shape[1]

    # Reshape to [ng, (r+2)*hd, in]
    fused_grouped = fused_qkv.reshape(num_groups, (r + 2) * head_dim, in_dim)

    # Split each group into q/k/v
    q_g = fused_grouped[:, :r * head_dim, :]      # [ng, r*hd, in]
    k_g = fused_grouped[:, r * head_dim:(r + 1) * head_dim, :]  # [ng, hd, in]
    v_g = fused_grouped[:, (r + 1) * head_dim:, :]  # [ng, hd, in]

    # Reshape back to full dimensions
    q = q_g.reshape(num_heads * head_dim, in_dim)
    k = k_g.reshape(num_groups * head_dim, in_dim)
    v = v_g.reshape(num_groups * head_dim, in_dim)

    return q.contiguous(), k.contiguous(), v.contiguous()


def _unfuse_gate_up(fused_weight: torch.Tensor, world: int = 1) -> tuple:
    """Unfuse an ALL-GATHERED linear_fc1 back to separate full gate and up weights.

    Inverse of _shard_gate_up. Each rank contributes [gate_local; up_local], so the
    gathered tensor is [gate_r0; up_r0; gate_r1; up_r1; ...] and must be de-interleaved
    by taking every other block -- a plain half/half split would return gate rows mixed
    with up rows once TP > 1.
    """
    if world <= 1:
        ffn = fused_weight.shape[0] // 2
        return fused_weight[:ffn].contiguous(), fused_weight[ffn:].contiguous()
    if fused_weight.shape[0] % (2 * world) != 0:
        raise RuntimeError(f"[eagle] fc1 rows={fused_weight.shape[0]} not divisible by 2*TP={2 * world}")
    blocks = torch.chunk(fused_weight, 2 * world, dim=0)
    gate = torch.cat([blocks[2 * i] for i in range(world)], dim=0)
    up = torch.cat([blocks[2 * i + 1] for i in range(world)], dim=0)
    return gate.contiguous(), up.contiguous()


def map_megatron_to_hf_draft(megatron_state: dict, num_heads: int, num_groups: int, head_dim: int, tp_group=None) -> dict:
    """Map MegatronEagle3DraftModel's state dict back to HF EAGLE3 draft format.

    Inverse of map_hf_to_megatron_draft. Performs:
    1. TP all-gather for sharded weights (linear_qkv, linear_fc1, linear_proj, linear_fc2, eagle_output_layer)
    2. Unfuse linear_qkv -> q/k/v, linear_fc1 -> gate/up
    3. Rename Megatron keys to HF keys

    Args:
        megatron_state: State dict from MegatronEagle3DraftModel (TP-sharded)
        num_heads: Number of attention heads
        num_groups: Number of KV groups (for GQA)
        head_dim: Dimension per head
        tp_group: TP group for all-gather (None = use global TP group)

    Returns:
        HF-format state dict with full (gathered, unfused) weights
    """
    hf_state = {}

    # Process each Megatron key
    for key, tensor in megatron_state.items():
        # Top-level buffers (t2d/d2t) - pass through unchanged
        if key in ("t2d", "d2t"):
            hf_state[key] = tensor
            continue

        # eagle_module.fc.weight -> fc.weight (REPLICATED, not TP; pass-through).
        # fc is a plain nn.Linear (draft_megatron.py:101), in _NO_TP_KEYS, so the load
        # side keeps it full on every rank. Gathering it here would concat TP identical
        # copies -> [tp*out, in] and crash the vLLM receiver. Matches lilac export
        # (draft_utils.py:805) and mirrors our own load side (_shard_for_tp -> _NO_TP_KEYS).
        if key == "eagle_module.fc.weight":
            hf_state["fc.weight"] = tensor

        # eagle_module.decoder.final_layernorm.weight -> norm.weight
        elif key == "eagle_module.decoder.final_layernorm.weight":
            hf_state["norm.weight"] = tensor

        # eagle_module.eagle_output_layer.weight -> lm_head.weight (column-parallel, needs gather)
        elif key == "eagle_module.eagle_output_layer.weight":
            gathered = _gather_tp_weight(tensor, dim=0, group=tp_group)
            hf_state["lm_head.weight"] = gathered

        # eagle_module.enorm.weight -> midlayer.input_layernorm.weight
        elif key == "eagle_module.enorm.weight":
            hf_state["midlayer.input_layernorm.weight"] = tensor

        # Layer-0 decoder layer mappings
        elif key == f"{_L0}.input_layernorm.weight":
            hf_state["midlayer.hidden_norm.weight"] = tensor

        elif key == f"{_L0}.pre_mlp_layernorm.weight":
            hf_state["midlayer.post_attention_layernorm.weight"] = tensor

        # linear_proj (row-parallel, needs gather on dim=1) -> o_proj
        elif key == f"{_L0}.self_attention.linear_proj.weight":
            gathered = _gather_tp_weight(tensor, dim=1, group=tp_group)
            hf_state["midlayer.self_attn.o_proj.weight"] = gathered

        # linear_fc2 (row-parallel, needs gather on dim=1) -> down_proj
        elif key == f"{_L0}.mlp.linear_fc2.weight":
            gathered = _gather_tp_weight(tensor, dim=1, group=tp_group)
            hf_state["midlayer.mlp.down_proj.weight"] = gathered

        # linear_qkv (column-parallel, fused) -> q/k/v (needs gather + unfuse)
        elif key == f"{_L0}.self_attention.linear_qkv.weight":
            gathered = _gather_tp_weight(tensor, dim=0, group=tp_group)
            q, k, v = _unfuse_qkv_from_megatron(gathered, num_heads, num_groups, head_dim)
            hf_state["midlayer.self_attn.q_proj.weight"] = q
            hf_state["midlayer.self_attn.k_proj.weight"] = k
            hf_state["midlayer.self_attn.v_proj.weight"] = v

        # linear_fc1 (column-parallel, fused) -> gate/up (needs gather + unfuse)
        elif key == f"{_L0}.mlp.linear_fc1.weight":
            gathered = _gather_tp_weight(tensor, dim=0, group=tp_group)
            gate, up = _unfuse_gate_up(gathered, world=_export_tp_world(tp_group))
            hf_state["midlayer.mlp.gate_proj.weight"] = gate
            hf_state["midlayer.mlp.up_proj.weight"] = up

        # embed_tokens is frozen from policy, skip
        elif key == "embed_tokens.weight":
            pass  # Not exported

        else:
            logger.warning(f"[eagle] Unrecognized Megatron draft key during export: {key}")

    # ⚠️ DO NOT add "model." prefix here!
    # vLLM's Eagle3LlamaForCausalLM.load_weights() automatically adds "model." prefix
    # to all weights except lm_head, d2t, and mask_hidden (see line 452-453)
    # If we add it here, it becomes "model.model.fc.weight" which causes KeyError

    return hf_state


def _load_hf_draft_state(draft_path: str) -> dict:
    """Load the HF draft ckpt state dict (safetensors preferred, then .bin)."""
    import glob

    state = {}
    if not draft_path or not os.path.isdir(draft_path):
        raise FileNotFoundError(f"[eagle] draft_model_path {draft_path!r} is not a local dir")
    try:
        from safetensors.torch import load_file

        for f in sorted(glob.glob(os.path.join(draft_path, "*.safetensors"))):
            state.update(load_file(f))
    except Exception:
        pass
    if not state:
        for f in sorted(glob.glob(os.path.join(draft_path, "*.bin"))):
            state.update(torch.load(f, map_location="cpu", weights_only=True))
    if not state:
        raise FileNotFoundError(f"[eagle] no weight files (*.safetensors/*.bin) in {draft_path!r}")
    return state



def _target_state(draft) -> dict:
    """Build {name: tensor} from params + buffers (avoids Megatron _get_extra_state)."""
    st = {name: p for name, p in draft.named_parameters()}  # draft.named_parameters()采集所有可训练参数 例如: {"eagle_module.fc.weight": Tensor([8000,4096]), ...}
    for name, buf in draft.named_buffers():   #draft.named_buffers():采集不可训练参数。# 例如: {"t2d": Tensor([32000]), "d2t": Tensor([151936])}
        if buf is not None:
            st[name] = buf
    return st


def load_megatron_draft_weights(draft, draft_path: str, tp_group=None) -> None:
    """Load + TP-shard the HF EAGLE3 draft ckpt into a MegatronEagle3DraftModel (in place).

    ``tp_group`` is the draft's TP group (None -> the global TP group). All col/row shard
    math uses its rank/size, so the shards match however the draft's layers were built.

    embed_tokens is intentionally NOT loaded here -- it is injected from the policy and
    frozen by engine_support._inject_and_freeze_draft_embed AFTER this call, so it is
    expected in `missing`. The draft's own trained lm_head (eagle_output_layer) IS loaded
    (EAGLE3 drafts ship a real head over the draft vocab; do not overwrite from policy).
    """
    global _ACTIVE_TP_GROUP
    cfg = draft.config
    num_heads = cfg.num_attention_heads
    num_groups = getattr(cfg, "num_query_groups", num_heads)
    head_dim = getattr(cfg, "kv_channels", cfg.hidden_size // num_heads)

    hf_state = _load_hf_draft_state(draft_path)
    model_state = _target_state(draft)

    _ACTIVE_TP_GROUP = tp_group
    try:
        mapped = map_hf_to_megatron_draft(hf_state, model_state, num_heads, num_groups, head_dim)
    finally:
        _ACTIVE_TP_GROUP = None

    missing, unexpected = draft.load_state_dict(mapped, strict=False)
    missing = [k for k in missing if not k.startswith("embed_tokens")]
    world = tp_group.size() if tp_group is not None else _tp_rank_world()[1]

    logger.warning(
        "eagle3: loaded MEGATRON draft weights (tp=%d, mapped=%d, missing=%d, unexpected=%d)",
        world, len(mapped), len(missing), len(unexpected),
    )
    if missing:
        logger.warning("eagle3: draft missing keys after load: %s", missing)
    if unexpected:
        logger.warning("eagle3: draft unexpected keys after load: %s", unexpected)
