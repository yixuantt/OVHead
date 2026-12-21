"""Rerank a retrieval dataset (BEIR / BRIGHT-Pro JSON or JSONL) using OVHead."""

import argparse
import json
import time
from pathlib import Path
from typing import List

import numpy as np

from ovhead import OVHeadReranker


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_eval_instances(
    input_path: Path,
    top_k_candidates: int = 100,
    truncate_words: int = 400,
    max_queries: int = 0,
    seed: int = 42,
) -> List[dict]:
    """Load retrieval queries and candidate passages from JSON or JSONL."""
    raw_text = input_path.read_text(encoding="utf-8").strip()
    if raw_text.startswith("["):
        rows = json.loads(raw_text)
    else:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    if max_queries > 0 and len(rows) > max_queries:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(rows), max_queries, replace=False)
        rows = [rows[i] for i in indices]

    instances: List[dict] = []
    for i, sample in enumerate(rows):
        paragraphs = list(sample["paragraphs"])
        if top_k_candidates > 0:
            paragraphs = paragraphs[:top_k_candidates]
        documents: List[str] = []
        document_ids: List[str] = []
        for pos, para in enumerate(paragraphs):
            text = (para.get("paragraph_text") or para.get("text") or "").strip()
            if truncate_words > 0:
                text = " ".join(text.split(" ")[:truncate_words])
            title = (para.get("title") or "").strip()
            documents.append(f"{title}\n{text}".strip())
            document_ids.append(str(para.get("idx", pos)))
        instances.append(
            {
                "idx": str(sample.get("idx", i)),
                "question": sample["question"],
                "documents": documents,
                "document_ids": document_ids,
            }
        )
    return instances


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank candidate passages with OVHead.")
    parser.add_argument("--model", required=True, help="HuggingFace model name or local path.")
    parser.add_argument(
        "--heads",
        required=True,
        help="Bundled preset (e.g. qwen3_4b_nq), JSON path, or 'L-H,L-H' string.",
    )
    parser.add_argument("--input", required=True, help="Input dataset JSON/JSONL file.")
    parser.add_argument("--output", required=True, help="Output JSON path for {qid: {doc_id: score}}.")
    parser.add_argument("--top-k-heads", type=int, default=16)
    parser.add_argument("--top-k-candidates", type=int, default=100)
    parser.add_argument("--max-queries", type=int, default=0, help="0 = evaluate all queries.")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--truncate-words", type=int, default=400)
    parser.add_argument("--max-doc-tokens", type=int, default=0)
    parser.add_argument("--chunk-tokens", type=int, default=None)
    parser.add_argument(
        "--no-reverse",
        action="store_true",
        help="Keep input candidate order instead of reversing (paper default reverses initial ranking).",
    )
    parser.add_argument("--device-map", choices=["auto", "single"], default="auto")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    instances = load_eval_instances(
        Path(args.input),
        top_k_candidates=args.top_k_candidates,
        truncate_words=args.truncate_words,
        max_queries=args.max_queries,
    )

    scores_out = {}
    if args.resume and out_path.exists():
        scores_out = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Resuming {len(scores_out)}/{len(instances)} queries", flush=True)

    device_map = {"": 0} if args.device_map == "single" else "auto"
    reranker = OVHeadReranker(
        model_name_or_path=args.model,
        heads=args.heads,
        top_k_heads=args.top_k_heads,
        max_new_tokens=args.max_new_tokens,
        truncate_words=0,
        max_doc_tokens=args.max_doc_tokens,
        device_map=device_map,
        chunk_tokens=args.chunk_tokens,
    )

    latencies = []
    t_start = time.perf_counter()
    for step, inst in enumerate(instances, start=1):
        qid = inst["idx"]
        if qid in scores_out:
            continue
        res = reranker.rerank(
            query=inst["question"],
            documents=inst["documents"],
            document_ids=inst["document_ids"],
            reverse_candidates=not args.no_reverse,
        )
        scores_out[qid] = res.scores
        latencies.append(res.timings.get("total_s", 0.0))
        print(
            f"[{step}/{len(instances)}] qid={qid} tokens={res.num_prompt_tokens} "
            f"total={res.timings.get('total_s', 0.0):.2f}s answer={res.generated_answer!r}",
            flush=True,
        )
        if args.checkpoint_every > 0 and len(scores_out) % args.checkpoint_every == 0:
            save_json(out_path, scores_out)

    ordered = {inst["idx"]: scores_out[inst["idx"]] for inst in instances if inst["idx"] in scores_out}
    save_json(out_path, ordered)
    mean_s = float(np.mean(latencies)) if latencies else 0.0
    print(
        f"Saved {len(ordered)} query rankings -> {out_path} "
        f"(mean {mean_s:.2f}s/query, total {time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
