

![OVHead Banner](assets/banner.png)

## Installation

```bash
git clone https://github.com/yixuantt/OVHead.git
cd OVHead
pip install -e .
```

Requires Python >= 3.10, PyTorch >= 2.4, Transformers >= 4.56, and Accelerate >= 0.26.

## Quick Start

```python
from ovhead import OVHeadReranker

reranker = OVHeadReranker(
    model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
    heads="qwen3_4b_nq",
    device_map="auto",
)

query = "Anna's delivery is box #84. Where was Anna's package left?"
passages = [
    "Nobody knew where Anna's package was left after the afternoon shift.",
    "Reception signed for box #84 at the front desk.",
    "Building maintenance scheduled elevator inspections for Tuesday morning.",
]

result = reranker.rerank(query=query, documents=passages)
for rank, (doc_id, score, idx) in enumerate(result.ranking, start=1):
    print(f"#{rank} ({score:+.3f}): {passages[idx]}")
```

## Pre-Selected Heads

Six top-16 head presets from the paper are bundled in [`src/ovhead/configs/`](src/ovhead/configs/):

| Preset | Backbone | Calibration Set |
| :--- | :--- | :--- |
| `qwen3_4b_nq` | `Qwen/Qwen3-4B-Instruct-2507` | Natural Questions |
| `qwen3_4b_bright_pro` | `Qwen/Qwen3-4B-Instruct-2507` | BRIGHT-Pro |
| `llama3_8b_nq` | `meta-llama/Llama-3.1-8B-Instruct` | Natural Questions |
| `llama3_8b_bright_pro` | `meta-llama/Llama-3.1-8B-Instruct` | BRIGHT-Pro |
| `smollm3_3b_nq` | `HuggingFaceTB/SmolLM3-3B` | Natural Questions |
| `smollm3_3b_bright_pro` | `HuggingFaceTB/SmolLM3-3B` | BRIGHT-Pro |

## CLI Usage

```bash
# Rerank a JSON/JSONL dataset (reverses candidate order by default; add --no-reverse to keep order)
python scripts/rerank_dataset.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --heads qwen3_4b_nq \
  --input data.json \
  --output rankings.json

# Calibrate top-K heads on a new backbone
python scripts/calibrate_heads.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --input calibration.json \
  --output custom_heads.json \
  --top-k 16
```

## Citation

```bibtex
@misc{tang2026lookingusingtrainingfreellm,
      title={Looking Is Not Using: Training-Free LLM Reranking via OV-Circuit Attribution}, 
      author={Yixuan Tang and Yi Yang},
      year={2026},
      eprint={2612.34997},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.34997}, 
}
```

## License

[MIT](LICENSE)
