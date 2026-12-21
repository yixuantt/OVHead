"""Offline OVHead calibration CLI: select top-K attention heads on labeled queries (Eq. 4)."""

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import List

import numpy as np

from ovhead import OVHeadReranker, compute_head_selection_scores


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_calibration_instances(
    input_path: Path,
    truncate_words: int = 400,
    shuffle_passages: bool = True,
    seed: int = 42,
) -> List[dict]:
    """Load calibration queries from a JSON list or JSONL file.

    Supported item schema (matches standard BEIR/NQ/BRIGHT-Pro JSON format):
      {
        "idx": "q1",
        "question": "...",
        "paragraphs": [
          {"idx": "d1", "title": "...", "paragraph_text": "...", "is_supporting": true},
          ...
        ],
        "gt_docs": ["d1"]  // optional alternative to per-paragraph "is_supporting"
      }
    """
    raw_text = input_path.read_text(encoding="utf-8").strip()
    if raw_text.startswith("["):
        rows = json.loads(raw_text)
    else:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    instances: List[dict] = []
    for global_idx, sample in enumerate(rows):
        paragraphs = list(sample["paragraphs"])
        gt_set = {str(x) for x in sample.get("gt_docs", [])}
        if shuffle_passages:
            random.Random(seed + global_idx).shuffle(paragraphs)

        documents: List[str] = []
        gold_indices: List[int] = []
        for pos, para in enumerate(paragraphs):
            text = (para.get("paragraph_text") or para.get("text") or "").strip()
            if truncate_words > 0:
                text = " ".join(text.split(" ")[:truncate_words])
            title = (para.get("title") or "").strip()
            documents.append(f"{title}\n{text}".strip())
            doc_id = str(para.get("idx", pos))
            is_pos = (doc_id in gt_set) if gt_set else bool(para.get("is_supporting"))
            if is_pos:
                gold_indices.append(pos)

        if not gold_indices:
            continue
        instances.append(
            {
                "idx": str(sample.get("idx", global_idx)),
                "question": sample["question"],
                "documents": documents,
                "gold_indices": gold_indices,
            }
        )
    return instances


def run_shard(args: argparse.Namespace) -> None:
    output_path = Path(args.output)
    shard_dir = output_path.parent / f".{output_path.stem}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = shard_dir / f"shard_{args.shard_id}.json"

    all_instances = load_calibration_instances(
        Path(args.input),
        truncate_words=args.truncate_words,
        shuffle_passages=not args.no_shuffle,
        seed=args.seed,
    )
    shard_instances = [
        inst
        for i, inst in enumerate(all_instances)
        if i % args.num_shards == args.shard_id
    ]

    records = {}
    if args.resume and ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt.get("model") == args.model and ckpt.get("num_shards") == args.num_shards:
            records = dict(ckpt.get("records", {}))
            print(
                f"[Shard {args.shard_id}] Resuming {len(records)}/{len(shard_instances)} queries",
                flush=True,
            )

    if not shard_instances:
        save_json(
            ckpt_path,
            {
                "model": args.model,
                "num_shards": args.num_shards,
                "shard_id": args.shard_id,
                "num_layers": None,
                "num_heads": None,
                "records": {},
            },
        )
        print(f"[Shard {args.shard_id}] Empty shard (0 queries)", flush=True)
        return

    if len(records) == len(shard_instances) and all(
        inst["idx"] in records for inst in shard_instances
    ):
        print(f"[Shard {args.shard_id}] Already complete ({len(records)} queries)", flush=True)
        return

    device_map = {"": 0} if args.device_map == "single" else "auto"
    reranker = OVHeadReranker(
        model_name_or_path=args.model,
        max_new_tokens=args.max_new_tokens,
        truncate_words=0,
        max_doc_tokens=args.max_doc_tokens,
        device_map=device_map,
        chunk_tokens=args.chunk_tokens,
    )

    t_start = time.perf_counter()
    for step, inst in enumerate(shard_instances, start=1):
        qid = inst["idx"]
        if qid in records:
            continue
        t0 = time.perf_counter()
        head_doc_mat, _, n_tokens, n_content = reranker.score_all_heads(
            inst["question"], inst["documents"]
        )
        r_h = compute_head_selection_scores(head_doc_mat, inst["gold_indices"])
        records[qid] = r_h.tolist()
        print(
            f"[Shard {args.shard_id}] {step}/{len(shard_instances)} qid={qid} "
            f"tokens={n_tokens} content_steps={n_content} time={time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        if args.checkpoint_every > 0 and len(records) % args.checkpoint_every == 0:
            save_json(
                ckpt_path,
                {
                    "model": args.model,
                    "num_shards": args.num_shards,
                    "shard_id": args.shard_id,
                    "num_layers": reranker.num_layers,
                    "num_heads": reranker.num_heads,
                    "records": records,
                },
            )

    save_json(
        ckpt_path,
        {
            "model": args.model,
            "num_shards": args.num_shards,
            "shard_id": args.shard_id,
            "num_layers": reranker.num_layers,
            "num_heads": reranker.num_heads,
            "records": records,
        },
    )
    print(
        f"[Shard {args.shard_id}] Finished {len(records)} queries in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )


def merge_shards(args: argparse.Namespace) -> None:
    output_path = Path(args.output)
    shard_dir = output_path.parent / f".{output_path.stem}_shards"
    all_instances = load_calibration_instances(
        Path(args.input),
        truncate_words=args.truncate_words,
        shuffle_passages=not args.no_shuffle,
        seed=args.seed,
    )
    expected_qids = [inst["idx"] for inst in all_instances]

    merged_records = {}
    num_layers = None
    num_heads = None
    for s in range(args.num_shards):
        ckpt_path = shard_dir / f"shard_{s}.json"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing shard checkpoint: {ckpt_path}")
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt.get("num_layers") is not None:
            num_layers = ckpt["num_layers"]
            num_heads = ckpt["num_heads"]
        merged_records.update(ckpt["records"])

    missing = [q for q in expected_qids if q not in merged_records]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} calibration queries: {missing[:5]}")

    mat = np.array([merged_records[q] for q in expected_qids], dtype=np.float64)
    mean_scores = mat.mean(axis=0)
    order = np.argsort(-mean_scores)
    ranked = [
        {
            "rank": rank,
            "layer": int(idx // num_heads),
            "head": int(idx % num_heads),
            "score": float(mean_scores[idx]),
        }
        for rank, idx in enumerate(order, start=1)
    ]
    top_entries = ranked[: args.top_k]
    top_heads = [[e["layer"], e["head"]] for e in top_entries]
    top_heads_str = ",".join(f"{l}-{h}" for l, h in top_heads)

    payload = {
        "method": "OVHead",
        "model": args.model,
        "input_file": str(args.input),
        "num_queries": len(expected_qids),
        "num_layers": num_layers,
        "num_heads": num_heads,
        "top_k": args.top_k,
        "top_heads": top_heads,
        "top_heads_str": top_heads_str,
        "ranked_heads": ranked[: max(args.top_k, 64)],
    }
    save_json(output_path, payload)
    shutil.rmtree(shard_dir, ignore_errors=True)
    print(f"Saved top-{args.top_k} OVHead config -> {output_path}", flush=True)
    print(f"Top heads: {top_heads_str}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate OVHead attention heads (Eq. 4).")
    parser.add_argument("--model", required=True, help="HuggingFace model name or local path.")
    parser.add_argument("--input", required=True, help="Path to labeled calibration JSON/JSONL.")
    parser.add_argument("--output", required=True, help="Output path for selected head JSON.")
    parser.add_argument("--top-k", type=int, default=16, help="Number of heads to select.")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--truncate-words", type=int, default=400)
    parser.add_argument("--max-doc-tokens", type=int, default=0)
    parser.add_argument("--chunk-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-shuffle", action="store_true", help="Keep original passage order.")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge-shards", action="store_true")
    parser.add_argument("--device-map", choices=["auto", "single"], default="auto")
    args = parser.parse_args()

    if args.merge_shards:
        merge_shards(args)
    else:
        run_shard(args)
        if args.num_shards == 1:
            merge_shards(args)


if __name__ == "__main__":
    main()
