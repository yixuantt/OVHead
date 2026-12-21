"""Core OVHead attribution math: answer directions, positive OV scoring, and head selection."""

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .prompts import is_content_token


def prepare_answer_directions(
    gen_steps: Sequence[dict],
    h_empty_steps: torch.Tensor,
) -> Tuple[List[int], torch.Tensor]:
    """Compute unit counterfactual answer directions u_t = normalize(h_doc,t - h_empty,t) (Eq. 2).

    Skips stopword and punctuation generation steps; falls back to all steps if none pass.
    """
    content_idx = [
        t for t, st in enumerate(gen_steps) if is_content_token(st["pred_str"])
    ]
    if not content_idx:
        content_idx = list(range(len(gen_steps)))

    h_doc = torch.stack([gen_steps[t]["h_doc"].float() for t in content_idx], dim=0)
    h_empty = h_empty_steps[content_idx].float()
    diff = h_doc - h_empty
    u_answer = diff / diff.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
    return content_idx, u_answer


def score_layer_ov(
    values_kv: torch.Tensor,
    w_o_sel: torch.Tensor,
    head_indices: Sequence[int],
    kv_group_size: int,
    u_answer: torch.Tensor,
    step_attns: Sequence[torch.Tensor],
    null_attn: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token positive OV scores for selected heads in one layer (Eq. 3).

    Args:
        values_kv: Value cache for prefix tokens, shape (num_kv_heads, doc_prefix_len, head_dim).
        w_o_sel: Output projection slices for selected heads, shape (hidden_size, num_sel, head_dim).
        head_indices: Attention head indices corresponding to w_o_sel and step_attns.
        kv_group_size: Number of query heads per KV head (num_heads // num_kv_heads).
        u_answer: Unit answer directions for content steps, shape (C, hidden_size).
        step_attns: List of C tensors of shape (num_sel, doc_prefix_len).
        null_attn: Baseline null-query attention of shape (num_sel, doc_prefix_len).

    Returns:
        CPU float32 tensor of shape (num_sel, doc_prefix_len).
    """
    dev = values_kv.device
    num_sel = len(head_indices)
    doc_len = values_kv.shape[1]
    num_steps = len(step_attns)

    by_kv: Dict[int, List[int]] = {}
    for local_i, h in enumerate(head_indices):
        by_kv.setdefault(int(h) // kv_group_size, []).append(local_i)

    # Pre-project u_t through W_O^(h): <W_O^(h) v_n, u_t> == <v_n, (W_O^(h))^T u_t>.
    proj = torch.einsum(
        "md,dhk->mhk",
        u_answer.to(device=dev, dtype=torch.float32),
        w_o_sel.to(device=dev, dtype=torch.float32),
    )
    a_null = null_attn.to(device=dev, dtype=torch.float32)
    values_f = values_kv.float()
    acc = torch.zeros((num_sel, doc_len), device=dev, dtype=torch.float32)

    for t in range(num_steps):
        a_cal = torch.clamp_min(
            step_attns[t].to(device=dev, dtype=torch.float32) - a_null, 0.0
        )
        for kv_g, local_idx in by_kv.items():
            vt = values_f[kv_g].transpose(0, 1)  # (head_dim, doc_prefix_len)
            ov_dot = torch.matmul(proj[t, local_idx, :], vt)
            acc[local_idx] += a_cal[local_idx] * torch.clamp_min(ov_dot, 0.0)
            del vt, ov_dot
        del a_cal

    acc.mul_(1.0 / float(num_steps))
    out = acc.cpu()
    del values_f, proj, a_null, acc
    return out


def aggregate_passage_scores(
    token_scores: torch.Tensor, doc_spans: Sequence[Tuple[int, int]]
) -> np.ndarray:
    """Sum per-token head scores across each passage span -> shape (num_heads, num_docs)."""
    num_heads = token_scores.shape[0]
    out = np.empty((num_heads, len(doc_spans)), dtype=np.float64)
    for doc_i, (start, end) in enumerate(doc_spans):
        out[:, doc_i] = token_scores[:, start:end].sum(dim=-1).numpy()
    return out


def zscore_rows(scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standardize each head's passage scores to zero mean and unit variance across candidates."""
    arr = np.asarray(scores, dtype=np.float64)
    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True)
    return (arr - mean) / np.maximum(std, eps)


def softmax_rows(scores: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax across candidate passages."""
    arr = np.asarray(scores, dtype=np.float64)
    shifted = arr - arr.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / exp_vals.sum(axis=1, keepdims=True)


def compute_head_selection_scores(
    head_doc_scores: np.ndarray, gold_indices: Sequence[int]
) -> np.ndarray:
    """Compute offline head informativeness R(h) = sum_{d in G} softmax(z(f(h, d))) (Eq. 4)."""
    if not gold_indices:
        return np.zeros(head_doc_scores.shape[0], dtype=np.float64)
    standardized = zscore_rows(head_doc_scores)
    probs = softmax_rows(standardized)
    return probs[:, list(gold_indices)].sum(axis=1)
