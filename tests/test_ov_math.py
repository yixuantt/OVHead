"""Unit and end-to-end tests verifying OVHead attribution math, hooks, prompts, and configs."""

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ovhead import (
    AVAILABLE_CONFIGS,
    OVHeadPromptBuilder,
    OVHeadReranker,
    aggregate_passage_scores,
    compute_head_selection_scores,
    is_content_token,
    load_head_config,
    parse_heads,
    prepare_answer_directions,
    score_layer_ov,
    softmax_rows,
    zscore_rows,
)


class _DummyByteTokenizer:
    """Minimal byte-level tokenizer for CPU end-to-end tests."""

    def __init__(self, name: str = "meta-llama/Llama-3.1-8B-Instruct"):
        self.name_or_path = name
        self.chat_template = None
        self.eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False):
        class Out:
            input_ids = [max(3, min(250, ord(c))) for c in text]

        return Out()

    def decode(self, token_ids, skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False):
        return "".join(chr(t) for t in token_ids if t >= 32)


def test_score_layer_ov_matches_explicit_equation():
    """Verify fast pre-projected score_layer_ov matches literal Eq. (3) under GQA."""
    torch.manual_seed(0)
    num_kv_heads = 2
    kv_group_size = 4
    num_heads = num_kv_heads * kv_group_size
    hidden_size = 16
    head_dim = 4
    doc_len = 12
    num_steps = 3

    selected_heads = [1, 3, 5, 6]
    values_kv = torch.randn(num_kv_heads, doc_len, head_dim)
    w_o_full = torch.randn(hidden_size, num_heads, head_dim)
    w_o_sel = w_o_full[:, selected_heads, :]
    u_answer = torch.randn(num_steps, hidden_size)
    u_answer = u_answer / u_answer.norm(dim=-1, keepdim=True)

    step_attns = [torch.rand(len(selected_heads), doc_len) for _ in range(num_steps)]
    null_attn = torch.rand(len(selected_heads), doc_len) * 0.5

    fast_out = score_layer_ov(
        values_kv=values_kv,
        w_o_sel=w_o_sel,
        head_indices=selected_heads,
        kv_group_size=kv_group_size,
        u_answer=u_answer,
        step_attns=step_attns,
        null_attn=null_attn,
    )

    expected = torch.zeros(len(selected_heads), doc_len)
    for local_i, h in enumerate(selected_heads):
        kv_g = h // kv_group_size
        w_h = w_o_full[:, h, :]
        ov_vecs = torch.matmul(values_kv[kv_g], w_h.T)
        for t in range(num_steps):
            a_cal = torch.clamp_min(step_attns[t][local_i] - null_attn[local_i], 0.0)
            proj = torch.clamp_min(torch.matmul(ov_vecs, u_answer[t]), 0.0)
            expected[local_i] += a_cal * proj
    expected /= float(num_steps)

    assert torch.allclose(fast_out, expected, atol=1e-5)


def test_prepare_answer_directions_filters_stopwords_and_normalizes():
    gen_steps = [
        {"pred_str": " the", "h_doc": torch.tensor([1.0, 0.0, 0.0])},
        {"pred_str": " front", "h_doc": torch.tensor([3.0, 4.0, 0.0])},
        {"pred_str": ".", "h_doc": torch.tensor([0.0, 1.0, 0.0])},
        {"pred_str": " desk", "h_doc": torch.tensor([0.0, 0.0, 5.0])},
    ]
    h_empty = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    c_idx, u = prepare_answer_directions(gen_steps, h_empty)
    assert c_idx == [1, 3]
    assert u.shape == (2, 3)
    assert torch.allclose(u.norm(dim=-1), torch.ones(2), atol=1e-6)
    assert torch.allclose(u[0], torch.tensor([0.6, 0.8, 0.0]), atol=1e-6)
    assert torch.allclose(u[1], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)


def test_prepare_answer_directions_fallback_when_all_stopwords():
    gen_steps = [
        {"pred_str": " the", "h_doc": torch.tensor([2.0, 0.0])},
        {"pred_str": ".", "h_doc": torch.tensor([0.0, 3.0])},
    ]
    h_empty = torch.zeros(2, 2)
    c_idx, u = prepare_answer_directions(gen_steps, h_empty)
    assert c_idx == [0, 1]
    assert u.shape == (2, 2)


def test_content_token_filter():
    assert is_content_token(" desk")
    assert is_content_token("0.0.0.0")
    assert not is_content_token(" the")
    assert not is_content_token("...")
    assert not is_content_token("a")


def test_passage_aggregation_and_head_selection():
    tok_scores = torch.tensor(
        [
            [1.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 4.0],
        ]
    )
    doc_scores = aggregate_passage_scores(tok_scores, [(0, 2), (2, 4)])
    assert np.allclose(doc_scores, [[3.0, 0.0], [0.0, 7.0]])

    z = zscore_rows(doc_scores)
    assert np.allclose(z.mean(axis=1), [0.0, 0.0], atol=1e-6)
    probs = softmax_rows(z)
    assert np.allclose(probs.sum(axis=1), [1.0, 1.0], atol=1e-6)

    r_h = compute_head_selection_scores(doc_scores, gold_indices=[1])
    assert r_h[1] > r_h[0]


def test_bundled_configs_and_parse_heads():
    assert len(AVAILABLE_CONFIGS) == 6
    for preset in AVAILABLE_CONFIGS:
        heads = load_head_config(preset)
        assert len(heads) == 16
        assert all(isinstance(l, int) and isinstance(h, int) for l, h in heads)
        assert len(load_head_config(preset, top_k=4)) == 4

    assert parse_heads("21-18, 23-11, 21-10") == [(21, 18), (23, 11), (21, 10)]
    assert parse_heads([[13, 6], [16, 1]], top_k=1) == [(13, 6)]

    with pytest.raises(FileNotFoundError, match="bundled presets"):
        parse_heads("nonexistent_preset")
    with pytest.raises(FileNotFoundError, match="bundled presets"):
        parse_heads("missing/config.json")


def test_prompt_builder_chat_formats():
    for name, expected_prefix in [
        ("Qwen/Qwen3-4B-Instruct-2507", "<|im_start|>user\n"),
        ("HuggingFaceTB/SmolLM3-3B", "<|im_start|>system\n/no_think<|im_end|>\n<|im_start|>user\n"),
        ("meta-llama/Llama-3.1-8B-Instruct", "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"),
    ]:
        pb = OVHeadPromptBuilder(_DummyByteTokenizer(name))
        assert pb.empty_user_prefix() == expected_prefix
        ids, spans = pb.build_doc_prefix(["first passage", "second passage"])
        assert len(spans) == 2
        assert spans[0][1] > spans[0][0] and spans[1][1] > spans[1][0]
        assert spans[1][0] > spans[0][1]
        assert len(ids) > spans[1][1]


def test_end_to_end_reranker_and_calibration_tiny_gqa_model():
    """Verify streaming hooks, rerank(), reverse_candidates, and calibrate_heads() on a tiny GQA LLM."""
    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
    )
    model = LlamaForCausalLM(cfg)
    tok = _DummyByteTokenizer()

    custom_heads = [(0, 0), (0, 2), (1, 1), (1, 3)]
    reranker = OVHeadReranker.from_model(
        model=model,
        tokenizer=tok,
        heads=custom_heads,
        max_new_tokens=4,
    )
    assert reranker.heads == custom_heads

    docs = ["alpha beta gamma", "delta epsilon zeta", "eta theta iota"]
    doc_ids = ["d_a", "d_b", "d_c"]
    res = reranker.rerank("which?", docs, document_ids=doc_ids, reverse_candidates=True)
    assert set(res.scores.keys()) == set(doc_ids)
    assert len(res.ranking) == 3
    for did, score, orig_idx in res.ranking:
        assert doc_ids[orig_idx] == did
        assert np.isfinite(score)
    assert res.num_prompt_tokens > 0
    assert res.num_content_steps >= 1

    cal = reranker.calibrate_heads(
        [
            {"question": "q1", "documents": docs, "gold_indices": [1]},
            {"question": "q2", "documents": docs, "gold_indices": [0, 2]},
        ],
        top_k=3,
        shuffle_passages=True,
    )
    assert len(cal["top_heads"]) == 3
    assert len(reranker.heads) == 3
