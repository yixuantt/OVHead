"""High-level OVHeadReranker API for training-free passage reranking and head calibration."""

import gc
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .configs import HeadPair, parse_heads
from .model_utils import get_kv_cache_tensors, patch_model_for_long_context
from .ov_scoring import (
    aggregate_passage_scores,
    compute_head_selection_scores,
    prepare_answer_directions,
    score_layer_ov,
    zscore_rows,
)
from .prompts import INST_OVHEAD, OVHeadPromptBuilder
from .streaming_attn import (
    capture_generation_steps,
    capture_null_last_attention,
    get_eos_ids,
    install_streaming_attention,
    prefill_doc_cache,
    resolve_attn_impl,
    run_empty_context_forward,
)


@dataclass
class RerankResult:
    """Output of OVHeadReranker.rerank()."""

    ranking: List[Tuple[str, float, int]]
    scores: Dict[str, float]
    generated_answer: str
    num_prompt_tokens: int
    num_content_steps: int
    timings: Dict[str, float] = field(default_factory=dict)


class OVHeadReranker:
    """Training-free LLM reranker via OV-circuit attribution (OVHead)."""

    def __init__(
        self,
        model_name_or_path: str,
        heads: Optional[Union[str, Path, Sequence[Sequence[int]]]] = None,
        top_k_heads: Optional[int] = None,
        max_new_tokens: int = 16,
        truncate_words: int = 400,
        max_doc_tokens: int = 0,
        device_map: Union[str, dict] = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "auto",
        chunk_tokens: Optional[int] = None,
        chat_format: str = "auto",
        query_instruction: str = INST_OVHEAD,
    ):
        self.model_name = model_name_or_path
        self.max_new_tokens = max_new_tokens
        self.chunk_tokens = chunk_tokens
        self.attn_implementation = attn_implementation

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        if device_map == "auto" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
            max_memory = {
                i: max(int(torch.cuda.mem_get_info(i)[0] * 0.80), 1024**3)
                for i in range(torch.cuda.device_count())
            }
            load_device_map: Union[str, dict] = "balanced"
        else:
            max_memory = None
            load_device_map = device_map

        load_kwargs = {
            "dtype": torch_dtype,
            "device_map": load_device_map,
            "attn_implementation": "sdpa" if attn_implementation == "auto" else attn_implementation,
            "low_cpu_mem_usage": True,
            "max_memory": max_memory,
        }

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **load_kwargs
        )
        self.model.eval()
        self._init_from_loaded_model(
            heads=heads,
            top_k_heads=top_k_heads,
            truncate_words=truncate_words,
            max_doc_tokens=max_doc_tokens,
            chat_format=chat_format,
            query_instruction=query_instruction,
        )

    @classmethod
    def from_model(
        cls,
        model,
        tokenizer,
        heads: Optional[Union[str, Path, Sequence[Sequence[int]]]] = None,
        top_k_heads: Optional[int] = None,
        max_new_tokens: int = 16,
        truncate_words: int = 400,
        max_doc_tokens: int = 0,
        attn_implementation: str = "auto",
        chunk_tokens: Optional[int] = None,
        chat_format: str = "auto",
        query_instruction: str = INST_OVHEAD,
    ) -> "OVHeadReranker":
        """Construct an OVHeadReranker from an already-loaded model and tokenizer."""
        inst = cls.__new__(cls)
        inst.model_name = getattr(model.config, "_name_or_path", "custom_model")
        inst.max_new_tokens = max_new_tokens
        inst.chunk_tokens = chunk_tokens
        inst.attn_implementation = attn_implementation
        inst.model = model
        inst.tokenizer = tokenizer
        inst.model.eval()
        inst._init_from_loaded_model(
            heads=heads,
            top_k_heads=top_k_heads,
            truncate_words=truncate_words,
            max_doc_tokens=max_doc_tokens,
            chat_format=chat_format,
            query_instruction=query_instruction,
        )
        return inst

    def _init_from_loaded_model(
        self,
        heads: Optional[Union[str, Path, Sequence[Sequence[int]]]],
        top_k_heads: Optional[int],
        truncate_words: int,
        max_doc_tokens: int,
        chat_format: str,
        query_instruction: str,
    ) -> None:
        patch_model_for_long_context(self.model)
        install_streaming_attention(self.model)
        self.resolved_attn_impl = resolve_attn_impl(self.model, self.attn_implementation)

        self.num_layers = int(self.model.config.num_hidden_layers)
        self.num_heads = int(self.model.config.num_attention_heads)
        self.num_kv_heads = int(self.model.config.num_key_value_heads)
        self.hidden_size = int(self.model.config.hidden_size)
        self.head_dim = getattr(self.model.config, "head_dim", None) or (
            self.hidden_size // self.num_heads
        )
        self.kv_group_size = self.num_heads // self.num_kv_heads
        self.eos_ids = get_eos_ids(self.model, self.tokenizer)

        self.prompt_builder = OVHeadPromptBuilder(
            self.tokenizer,
            max_doc_tokens=max_doc_tokens,
            truncate_words=truncate_words,
            query_instruction=query_instruction,
            chat_format=chat_format,
        )

        self.heads: List[HeadPair] = []
        if heads is not None:
            self.set_heads(heads, top_k=top_k_heads)

    def set_heads(
        self,
        heads: Union[str, Path, Sequence[Sequence[int]]],
        top_k: Optional[int] = None,
    ) -> None:
        """Set or update the selected (layer, head) pairs used for reranking."""
        parsed = parse_heads(heads, top_k=top_k)
        for layer, head in parsed:
            if not (0 <= layer < self.num_layers and 0 <= head < self.num_heads):
                raise ValueError(
                    f"Head ({layer}, {head}) out of bounds for "
                    f"{self.num_layers} layers x {self.num_heads} heads"
                )
        self.heads = parsed

    @staticmethod
    def _group_heads_by_layer(
        heads: Sequence[HeadPair],
    ) -> Tuple[List[int], Dict[int, List[int]], Dict[int, List[int]]]:
        by_layer: Dict[int, List[int]] = {}
        slots_by_layer: Dict[int, List[int]] = {}
        for slot, (layer, head) in enumerate(heads):
            by_layer.setdefault(layer, []).append(head)
            slots_by_layer.setdefault(layer, []).append(slot)
        return sorted(by_layer), by_layer, slots_by_layer

    def _compute_head_passage_matrix(
        self,
        query: str,
        documents: Sequence[str],
        target_heads: Sequence[HeadPair],
        chunk_tokens: Optional[int] = None,
    ) -> Tuple[np.ndarray, str, int, int, Dict[str, float]]:
        doc_prefix_ids, doc_spans = self.prompt_builder.build_doc_prefix(list(documents))
        doc_prefix_len = len(doc_prefix_ids)
        query_suffix = self.prompt_builder.build_suffix(query)
        null_suffix = self.prompt_builder.build_suffix("N/A")
        total_prompt_tokens = doc_prefix_len + len(query_suffix)
        eval_layers, by_layer, slots_by_layer = self._group_heads_by_layer(target_heads)

        def _run_once(cur_chunk: Optional[int]):
            t0 = time.perf_counter()
            with torch.inference_mode():
                doc_cache = prefill_doc_cache(
                    self.model,
                    doc_prefix_ids,
                    chunk_tokens=cur_chunk,
                    attn_implementation=self.resolved_attn_impl,
                )
                t_prefill = time.perf_counter() - t0

                t_ov0 = time.perf_counter()
                null_attn = capture_null_last_attention(
                    self.model,
                    doc_cache,
                    doc_prefix_len,
                    null_suffix,
                    by_layer,
                    attn_implementation=self.resolved_attn_impl,
                )
                gen_steps = capture_generation_steps(
                    self.model,
                    self.tokenizer,
                    doc_cache,
                    doc_prefix_len,
                    query_suffix,
                    self.max_new_tokens,
                    by_layer,
                    self.eos_ids,
                    attn_implementation=self.resolved_attn_impl,
                )
                pred_toks = [st["pred_tok"] for st in gen_steps]
                t_cf0 = time.perf_counter()
                h_empty = run_empty_context_forward(
                    self.model,
                    self.prompt_builder,
                    query_suffix,
                    pred_toks,
                    attn_implementation=self.resolved_attn_impl,
                )
                t_cf = time.perf_counter() - t_cf0

                content_idx, u_answer = prepare_answer_directions(gen_steps, h_empty)
                head_doc_mat = np.zeros(
                    (len(target_heads), len(doc_spans)), dtype=np.float64
                )

                for layer_idx in eval_layers:
                    heads = by_layer[layer_idx]
                    slots = slots_by_layer[layer_idx]
                    _, values_full = get_kv_cache_tensors(doc_cache, layer_idx)
                    values_kv = values_full[0][:, :doc_prefix_len, :]
                    w_o_sel = (
                        self.model.model.layers[layer_idx]
                        .self_attn.o_proj.weight.view(
                            self.hidden_size, self.num_heads, self.head_dim
                        )[:, heads, :]
                    )
                    step_attns = [gen_steps[t]["attn"][layer_idx] for t in content_idx]
                    tok_scores = score_layer_ov(
                        values_kv=values_kv,
                        w_o_sel=w_o_sel,
                        head_indices=heads,
                        kv_group_size=self.kv_group_size,
                        u_answer=u_answer,
                        step_attns=step_attns,
                        null_attn=null_attn[layer_idx],
                    )
                    head_doc_mat[slots, :] = aggregate_passage_scores(
                        tok_scores, doc_spans
                    )
                    del tok_scores, step_attns

                gen_text = self.tokenizer.decode(pred_toks, skip_special_tokens=True).strip()
                t_ov = time.perf_counter() - t_ov0
                del doc_cache, gen_steps, null_attn, h_empty, u_answer

            timings = {
                "prefill_s": t_prefill,
                "empty_context_s": t_cf,
                "ov_scoring_s": t_ov,
                "total_s": time.perf_counter() - t0,
            }
            return head_doc_mat, gen_text, total_prompt_tokens, len(content_idx), timings

        eff_chunk = self.chunk_tokens if chunk_tokens is None else chunk_tokens
        try:
            result = _run_once(eff_chunk)
        except torch.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            result = _run_once(512)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        document_ids: Optional[Sequence[str]] = None,
        reverse_candidates: bool = False,
    ) -> RerankResult:
        """Rerank candidate passages for a query using the selected OVHead heads (Eq. 5).

        Args:
            query: Input query string.
            documents: Candidate passage texts.
            document_ids: Optional IDs aligned with documents; defaults to "0", "1", ...
            reverse_candidates: If True, reverses candidate order in the prompt so higher-ranked
                first-stage candidates sit closer to the query (default in our benchmark protocol).
        """
        if not self.heads:
            raise RuntimeError(
                "No OVHead heads configured. Pass `heads=...` to OVHeadReranker or call "
                "`set_heads(...)` / `calibrate_heads(...)` first."
            )
        if not documents:
            return RerankResult(
                ranking=[],
                scores={},
                generated_answer="",
                num_prompt_tokens=0,
                num_content_steps=0,
            )

        doc_ids = (
            [str(d) for d in document_ids]
            if document_ids is not None
            else [str(i) for i in range(len(documents))]
        )
        if len(doc_ids) != len(documents):
            raise ValueError("document_ids and documents must have the same length")

        indices = list(range(len(documents)))
        if reverse_candidates:
            indices = indices[::-1]
        ordered_docs = [documents[i] for i in indices]
        ordered_ids = [doc_ids[i] for i in indices]

        head_doc_mat, gen_text, prompt_tokens, n_content, timings = (
            self._compute_head_passage_matrix(query, ordered_docs, self.heads)
        )
        # Eq. (5): standardize f(h, d_i) per head across candidates, then sum over H_K.
        doc_scores = zscore_rows(head_doc_mat).sum(axis=0)

        score_map = {
            doc_id: float(doc_scores[pos]) for pos, doc_id in enumerate(ordered_ids)
        }
        ranking = sorted(
            [
                (ordered_ids[pos], float(doc_scores[pos]), indices[pos])
                for pos in range(len(ordered_ids))
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        return RerankResult(
            ranking=ranking,
            scores=score_map,
            generated_answer=gen_text,
            num_prompt_tokens=prompt_tokens,
            num_content_steps=n_content,
            timings=timings,
        )

    def score_all_heads(
        self, query: str, documents: Sequence[str]
    ) -> Tuple[np.ndarray, str, int, int]:
        """Compute raw OVHead passage scores f(h, d_i) for every head in the model."""
        all_heads = [
            (layer, head)
            for layer in range(self.num_layers)
            for head in range(self.num_heads)
        ]
        head_doc_mat, gen_text, prompt_tokens, n_content, _ = (
            self._compute_head_passage_matrix(query, documents, all_heads)
        )
        return head_doc_mat, gen_text, prompt_tokens, n_content

    def calibrate_heads(
        self,
        calibration_queries: Sequence[dict],
        top_k: int = 16,
        shuffle_passages: bool = True,
        seed: int = 42,
        update_heads: bool = True,
    ) -> dict:
        """Select top-K OVHead attention heads from labeled calibration queries (Eq. 4).

        Each item in calibration_queries must have:
            - "question": str
            - "documents": list[str]
            - "gold_indices": list[int]  (0-based indices of relevant passages in documents)
        """
        per_query_scores = []
        for q_idx, item in enumerate(calibration_queries):
            gold_set = set(int(i) for i in item["gold_indices"])
            if not gold_set:
                continue
            docs = list(item["documents"])
            order = list(range(len(docs)))
            if shuffle_passages:
                random.Random(seed + q_idx).shuffle(order)
            shuffled_docs = [docs[i] for i in order]
            gold_indices = [pos for pos, orig in enumerate(order) if orig in gold_set]
            head_doc_mat, _, _, _ = self.score_all_heads(
                item["question"], shuffled_docs
            )
            r_h = compute_head_selection_scores(head_doc_mat, gold_indices)
            per_query_scores.append(r_h)

        if not per_query_scores:
            raise ValueError("No valid calibration queries with non-empty gold_indices")

        mean_scores = np.mean(np.stack(per_query_scores, axis=0), axis=0)
        order = np.argsort(-mean_scores)
        ranked = [
            {
                "rank": rank,
                "layer": int(idx // self.num_heads),
                "head": int(idx % self.num_heads),
                "score": float(mean_scores[idx]),
            }
            for rank, idx in enumerate(order, start=1)
        ]
        top_entries = ranked[:top_k]
        top_heads = [[e["layer"], e["head"]] for e in top_entries]
        top_heads_str = ",".join(f"{l}-{h}" for l, h in top_heads)

        if update_heads:
            self.set_heads(top_heads)

        return {
            "method": "OVHead",
            "model": self.model_name,
            "num_queries": len(per_query_scores),
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "top_k": top_k,
            "top_heads": top_heads,
            "top_heads_str": top_heads_str,
            "ranked_heads": ranked[: max(top_k, 64)],
        }
