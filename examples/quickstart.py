"""Minimal OVHead quickstart example (reproduces the Figure 1 delivery example)."""

from ovhead import OVHeadReranker


def main() -> None:
    reranker = OVHeadReranker(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        heads="qwen3_4b_nq",  # bundled top-16 OVHead preset
        device_map="auto",
    )

    query = "Anna's delivery is box #84. Where was Anna's package left?"
    passages = [
        "Nobody knew where Anna's package was left after the afternoon shift.",
        "Reception signed for box #84 at the front desk.",
        "Building maintenance scheduled elevator inspections for Tuesday morning.",
    ]

    result = reranker.rerank(query=query, documents=passages)
    print(f"Generated brief answer: {result.generated_answer}\n")
    print("OVHead ranking:")
    for rank, (doc_id, score, orig_idx) in enumerate(result.ranking, start=1):
        print(f"  #{rank} (doc {doc_id}, score={score:+.3f}): {passages[orig_idx]}")


if __name__ == "__main__":
    main()
