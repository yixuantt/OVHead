"""Memory-efficient streaming attention capture for OVHead."""

import importlib.util
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .model_utils import crop_kv_cache, get_kv_cache_seq_len, get_kv_cache_tensors

_HAS_FLASH_ATTN = importlib.util.find_spec("flash_attn") is not None


def resolve_attn_impl(model, preferred: str = "auto") -> str:
    """Select flash_attention_2 only when installed and supported by the model's device/dtype."""
    if preferred != "auto":
        return preferred
    if not _HAS_FLASH_ATTN or not torch.cuda.is_available():
        return "sdpa"
    weight = model.model.embed_tokens.weight
    if weight.device.type != "cuda" or weight.dtype not in (torch.float16, torch.bfloat16):
        return "sdpa"
    major, _ = torch.cuda.get_device_capability(weight.device)
    return "flash_attention_2" if major >= 8 else "sdpa"


def get_eos_ids(model, tokenizer) -> set:
    """Collect all EOS token IDs configured on tokenizer or model."""
    eos_ids = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            eos_ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            eos_ids.update(int(x) for x in src)
    return eos_ids


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@dataclass
class StreamingAttentionContext:
    """Mutable hook state controlling streaming attention capture over the passage prefix."""

    active: bool = False
    mode: str = "last"  # "last" (null-query last token) or "step" (1-token decoding step)
    layers: Dict[int, List[int]] = field(default_factory=dict)
    doc_prefix_len: int = 0
    attn_last: Dict[int, torch.Tensor] = field(default_factory=dict)
    attn_step: Dict[int, torch.Tensor] = field(default_factory=dict)

    def reset_buffers(self) -> None:
        self.attn_last.clear()
        self.attn_step.clear()


def install_streaming_attention(model) -> StreamingAttentionContext:
    """Wrap self-attention layers to capture per-head prefix attention without OOM."""
    if hasattr(model, "_ovhead_streaming_ctx"):
        return model._ovhead_streaming_ctx

    ctx = StreamingAttentionContext()
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    kv_group_size = num_heads // num_kv_heads

    for layer_idx, layer in enumerate(model.model.layers):
        attn_mod = layer.self_attn
        original_forward = attn_mod.forward

        def make_forward(idx, mod, orig_fwd):
            def wrapped_forward(
                hidden_states,
                position_embeddings,
                attention_mask=None,
                **kwargs,
            ):
                output = orig_fwd(
                    hidden_states,
                    position_embeddings,
                    attention_mask=attention_mask,
                    **kwargs,
                )
                past_kv = kwargs.get("past_key_values")
                if past_kv is None:
                    past_kv = kwargs.get("past_key_value")
                if not ctx.active or past_kv is None:
                    return output

                req_heads = ctx.layers.get(idx, [])
                if not req_heads:
                    return output

                doc_len = ctx.doc_prefix_len
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, mod.head_dim)
                if hasattr(mod, "q_proj"):
                    q_lin = mod.q_proj(hidden_states)
                elif hasattr(mod, "qkv_proj"):
                    q_dim = num_heads * mod.head_dim
                    q_bias = (
                        mod.qkv_proj.bias[:q_dim] if mod.qkv_proj.bias is not None else None
                    )
                    q_lin = F.linear(hidden_states, mod.qkv_proj.weight[:q_dim], q_bias)
                else:
                    raise AttributeError(
                        f"Unsupported attention module without q_proj/qkv_proj: {type(mod)}"
                    )

                q = q_lin.view(hidden_shape)
                if hasattr(mod, "q_norm") and mod.q_norm is not None:
                    q = mod.q_norm(q)
                query_states = q.transpose(1, 2)

                if getattr(mod, "use_rope", True):
                    cos, sin = position_embeddings
                    rotary_dim = cos.shape[-1]
                    if rotary_dim == query_states.shape[-1]:
                        query_states = (query_states * cos.unsqueeze(1)) + (
                            _rotate_half(query_states) * sin.unsqueeze(1)
                        )
                    else:
                        q_rot = query_states[..., :rotary_dim]
                        q_pass = query_states[..., rotary_dim:]
                        q_rot = (q_rot * cos.unsqueeze(1)) + (
                            _rotate_half(q_rot) * sin.unsqueeze(1)
                        )
                        query_states = torch.cat([q_rot, q_pass], dim=-1)

                key_states, _ = get_kv_cache_tensors(past_kv, idx)
                scaling = getattr(mod, "scaling", 1.0 / math.sqrt(mod.head_dim))

                heads_by_kv: Dict[int, List[tuple]] = {}
                for pos, h in enumerate(req_heads):
                    heads_by_kv.setdefault(h // kv_group_size, []).append((pos, h))

                # Both "last" (final suffix token) and "step" (1-token decode) attend
                # from query position -1 over all past keys (no future keys to mask).
                out_attn = torch.empty((len(req_heads), doc_len), dtype=torch.float32)
                for g, pos_heads in heads_by_kv.items():
                    k_g = key_states[0, g, :, :]
                    h_ids = [h for _, h in pos_heads]
                    pos_ids = [p for p, _ in pos_heads]
                    q_last = query_states[0, h_ids, -1:, :].to(
                        device=k_g.device, dtype=k_g.dtype
                    )
                    scores = torch.matmul(q_last, k_g.transpose(0, 1)) * scaling
                    probs = F.softmax(scores.float(), dim=-1)
                    doc_probs = probs[:, 0, :doc_len].cpu()
                    for local_i, out_pos in enumerate(pos_ids):
                        out_attn[out_pos] = doc_probs[local_i]
                    del k_g, q_last, scores, probs, doc_probs

                if ctx.mode == "last":
                    ctx.attn_last[idx] = out_attn
                elif ctx.mode == "step":
                    ctx.attn_step[idx] = out_attn
                else:
                    raise ValueError(f"Unknown streaming attention mode: {ctx.mode}")

                del query_states, q
                return output

            return wrapped_forward

        attn_mod.forward = make_forward(layer_idx, attn_mod, original_forward)

    model._ovhead_streaming_ctx = ctx
    return ctx


def prefill_doc_cache(
    model,
    doc_prefix_ids: List[int],
    chunk_tokens: Optional[int] = None,
    attn_implementation: str = "auto",
):
    """Prefill the shared passage prefix in chunks using SDPA/FlashAttention."""
    ctx = install_streaming_attention(model)
    ctx.active = False
    prefix_len = len(doc_prefix_ids)
    if chunk_tokens is None:
        if prefix_len > 90000:
            chunk_tokens = 1024
        elif prefix_len > 80000:
            chunk_tokens = 2048
        else:
            chunk_tokens = 4096

    input_device = model.model.embed_tokens.weight.device
    model.config._attn_implementation = resolve_attn_impl(model, attn_implementation)

    rotary_emb = getattr(model.model, "rotary_emb", None)
    orig_rope_type = None
    if rotary_emb is not None and getattr(rotary_emb, "rope_type", None) == "longrope":
        orig_max = getattr(
            rotary_emb.config,
            "original_max_position_embeddings",
            rotary_emb.config.max_position_embeddings,
        )
        if prefix_len > orig_max:
            if not hasattr(rotary_emb, "long_inv_freq"):
                rotary_emb.long_inv_freq, _ = rotary_emb.rope_init_fn(
                    rotary_emb.config, input_device, seq_len=orig_max + 1
                )
            rotary_emb.register_buffer(
                "inv_freq",
                rotary_emb.long_inv_freq.to(rotary_emb.inv_freq.device),
                persistent=False,
            )
            orig_rope_type = rotary_emb.rope_type
            rotary_emb.rope_type = "default"

    doc_cache = None
    try:
        for start in range(0, prefix_len, chunk_tokens):
            end = min(start + chunk_tokens, prefix_len)
            chunk_tensor = torch.tensor(
                doc_prefix_ids[start:end], dtype=torch.long, device=input_device
            ).unsqueeze(0)
            out = model.model(
                input_ids=chunk_tensor,
                past_key_values=doc_cache,
                use_cache=True,
                output_attentions=False,
            )
            doc_cache = out.past_key_values
            del out, chunk_tensor
    finally:
        if orig_rope_type is not None:
            rotary_emb.rope_type = orig_rope_type

    if doc_cache is None or get_kv_cache_seq_len(doc_cache) != prefix_len:
        seen = None if doc_cache is None else get_kv_cache_seq_len(doc_cache)
        raise RuntimeError(f"Unexpected doc_cache seq_len {seen} != {prefix_len}")
    return doc_cache


def capture_null_last_attention(
    model,
    doc_cache,
    doc_prefix_len: int,
    null_suffix_ids: List[int],
    layers_heads: Dict[int, List[int]],
    attn_implementation: str = "auto",
) -> Dict[int, torch.Tensor]:
    """Forward the null-query suffix [D; 'N/A'], capture last-token attention, and crop cache."""
    ctx = install_streaming_attention(model)
    ctx.reset_buffers()
    ctx.mode = "last"
    ctx.layers = layers_heads
    ctx.doc_prefix_len = doc_prefix_len
    ctx.active = True
    input_device = model.model.embed_tokens.weight.device
    model.config._attn_implementation = resolve_attn_impl(model, attn_implementation)
    try:
        t_tensor = torch.tensor(
            null_suffix_ids, dtype=torch.long, device=input_device
        ).unsqueeze(0)
        _ = model.model(
            input_ids=t_tensor,
            past_key_values=doc_cache,
            use_cache=True,
            output_attentions=False,
        )
        del t_tensor
        attn_last = dict(ctx.attn_last)
    finally:
        ctx.active = False
        ctx.reset_buffers()
        crop_kv_cache(doc_cache, doc_prefix_len)
    return attn_last


def capture_generation_steps(
    model,
    tokenizer,
    doc_cache,
    doc_prefix_len: int,
    query_suffix_ids: List[int],
    max_new_tokens: int,
    layers_heads: Dict[int, List[int]],
    eos_ids: set,
    attn_implementation: str = "auto",
) -> List[dict]:
    """Greedy-decode up to max_new_tokens, capturing final hidden states and prefix attention."""
    ctx = install_streaming_attention(model)
    input_device = model.model.embed_tokens.weight.device
    lm_weight = model.lm_head.weight
    lm_device = lm_weight.device
    lm_dtype = lm_weight.dtype
    model.config._attn_implementation = resolve_attn_impl(model, attn_implementation)
    steps: List[dict] = []
    try:
        if len(query_suffix_ids) > 1:
            ctx.active = False
            sp = torch.tensor(
                query_suffix_ids[:-1], dtype=torch.long, device=input_device
            ).unsqueeze(0)
            _ = model.model(
                input_ids=sp,
                past_key_values=doc_cache,
                use_cache=True,
                output_attentions=False,
            )
            del sp

        ctx.mode = "step"
        ctx.layers = layers_heads
        ctx.doc_prefix_len = doc_prefix_len
        cur_tok = query_suffix_ids[-1]
        for step_idx in range(max_new_tokens):
            ctx.reset_buffers()
            ctx.active = True
            ct = torch.tensor([[cur_tok]], dtype=torch.long, device=input_device)
            out = model.model(
                input_ids=ct,
                past_key_values=doc_cache,
                use_cache=True,
                output_attentions=False,
            )
            del ct
            ctx.active = False
            h_doc = out.last_hidden_state[0, -1].detach().float().cpu()
            logits = model.lm_head(
                out.last_hidden_state[:, -1:, :].to(device=lm_device, dtype=lm_dtype)
            )[0, 0]
            next_tok = int(logits.argmax().item())
            del out, logits

            if step_idx > 0 and next_tok in eos_ids:
                ctx.reset_buffers()
                break

            attn_map = dict(ctx.attn_step)
            ctx.reset_buffers()
            pred_str = tokenizer.decode([next_tok], clean_up_tokenization_spaces=False)
            steps.append(
                {
                    "pred_tok": next_tok,
                    "pred_str": pred_str,
                    "h_doc": h_doc,
                    "attn": attn_map,
                }
            )
            if next_tok in eos_ids:
                break
            cur_tok = next_tok
    finally:
        ctx.active = False
        ctx.reset_buffers()
        crop_kv_cache(doc_cache, doc_prefix_len)
    return steps


def run_empty_context_forward(
    model,
    prompt_builder,
    query_suffix_ids: List[int],
    pred_toks: List[int],
    attn_implementation: str = "auto",
) -> torch.Tensor:
    """Run [q; y_{<t}] without passages to obtain prior hidden states h_empty."""
    if not pred_toks:
        raise ValueError("pred_toks must be non-empty")
    ctx = install_streaming_attention(model)
    ctx.active = False
    prefix_ids = prompt_builder.encode(prompt_builder.empty_user_prefix())
    full_ids = prefix_ids + query_suffix_ids + pred_toks[:-1]
    input_device = model.model.embed_tokens.weight.device
    model.config._attn_implementation = resolve_attn_impl(model, attn_implementation)

    t_tensor = torch.tensor(full_ids, dtype=torch.long, device=input_device).unsqueeze(0)
    out = model.model(
        input_ids=t_tensor,
        past_key_values=None,
        use_cache=False,
        output_attentions=False,
    )
    num_steps = len(pred_toks)
    start_pos = len(prefix_ids) + len(query_suffix_ids) - 1
    h_empty = (
        out.last_hidden_state[0, start_pos : start_pos + num_steps]
        .detach()
        .float()
        .cpu()
    )
    if h_empty.shape[0] != num_steps:
        raise RuntimeError(
            f"Empty-context forward shape mismatch: {h_empty.shape[0]} != {num_steps}"
        )
    del out, t_tensor
    return h_empty
