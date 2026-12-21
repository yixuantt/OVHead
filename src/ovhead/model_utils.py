"""Memory-efficient long-context patches and KV-cache helpers for Transformers models."""

from typing import Tuple

import torch


def gated_mlp_forward(mlp, hidden_states: torch.Tensor) -> torch.Tensor:
    return mlp.down_proj(
        mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
    )


def chunked_gated_mlp_forward(
    mlp, hidden_states: torch.Tensor, chunk_tokens: int = 4096
) -> torch.Tensor:
    if hidden_states.shape[-2] <= chunk_tokens:
        return gated_mlp_forward(mlp, hidden_states)
    output_shape = hidden_states.shape
    flat_states = hidden_states.reshape(-1, output_shape[-1])
    flat_output = torch.empty_like(flat_states)
    for start in range(0, flat_states.shape[0], chunk_tokens):
        end = min(start + chunk_tokens, flat_states.shape[0])
        flat_output[start:end] = gated_mlp_forward(mlp, flat_states[start:end])
    return flat_output.view(output_shape)


def patch_gated_mlp(mlp, chunk_tokens: int = 4096) -> None:
    original_forward = mlp.forward

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-2] <= chunk_tokens:
            return original_forward(hidden_states)
        return chunked_gated_mlp_forward(mlp, hidden_states, chunk_tokens)

    mlp.forward = forward


def patch_llama_rotary() -> None:
    from transformers.models.llama import modeling_llama

    if getattr(modeling_llama.apply_rotary_pos_emb, "_ovhead_memory_efficient", False):
        return
    original_apply = modeling_llama.apply_rotary_pos_emb
    rotate_half = modeling_llama.rotate_half

    def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        if q.shape[-2] <= 4096:
            return original_apply(q, k, cos, sin, position_ids, unsqueeze_dim)
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q * cos).addcmul_(rotate_half(q), sin)
        k_embed = (k * cos).addcmul_(rotate_half(k), sin)
        return q_embed, k_embed

    apply_rotary_pos_emb._ovhead_memory_efficient = True
    modeling_llama.apply_rotary_pos_emb = apply_rotary_pos_emb


def patch_tokenwise_module(module, chunk_tokens: int = 4096) -> None:
    original_forward = module.forward

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-2] <= chunk_tokens:
            return original_forward(hidden_states)
        output_shape = hidden_states.shape
        flat_states = hidden_states.reshape(-1, output_shape[-1])
        flat_output = torch.empty_like(flat_states)
        for start in range(0, flat_states.shape[0], chunk_tokens):
            end = min(start + chunk_tokens, flat_states.shape[0])
            flat_output[start:end] = original_forward(flat_states[start:end])
        return flat_output.view(output_shape)

    module.forward = forward


def patch_rms_norms(model) -> None:
    norm_names = {"LlamaRMSNorm", "Qwen3RMSNorm", "Phi3RMSNorm", "SmolLM3RMSNorm"}
    for module in model.modules():
        if module.__class__.__name__ in norm_names:
            patch_tokenwise_module(module)


def patch_model_for_long_context(model) -> None:
    """Apply chunked MLP/RMSNorm/RoPE patches to prevent peak VRAM spikes on long contexts."""
    patch_rms_norms(model)
    model_type = getattr(model.config, "model_type", "")
    if model_type == "llama":
        for layer in model.model.layers:
            patch_gated_mlp(layer.mlp)
        patch_llama_rotary()
    elif model_type in ("qwen3", "smollm3", "qwen2"):
        for layer in model.model.layers:
            if hasattr(layer.mlp, "gate_proj") and hasattr(layer.mlp, "up_proj"):
                patch_gated_mlp(layer.mlp)
    elif model_type == "phi3":
        for layer in model.model.layers:
            patch_tokenwise_module(layer.mlp)


def get_kv_cache_tensors(past_key_values, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Retrieve (keys, values) tensors for a layer across Transformers DynamicCache versions."""
    if hasattr(past_key_values, "layers"):
        layer_cache = past_key_values.layers[layer_idx]
        return layer_cache.keys, layer_cache.values
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
    return past_key_values[layer_idx][0], past_key_values[layer_idx][1]


def get_kv_cache_seq_len(past_key_values) -> int:
    """Return current sequence length stored in the KV cache."""
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    keys, _ = get_kv_cache_tensors(past_key_values, 0)
    return int(keys.shape[2])


def crop_kv_cache(past_key_values, target_len: int) -> None:
    """Crop KV cache in-place back to target_len tokens."""
    past_key_values.crop(target_len)
    cur_len = get_kv_cache_seq_len(past_key_values)
    if cur_len != target_len:
        raise RuntimeError(f"KV cache crop failed: expected {target_len}, got {cur_len}")
