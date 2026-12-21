"""Head configuration loader for bundled and custom OVHead head sets."""

import json
import re
from importlib.resources import files
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

HeadPair = Tuple[int, int]

_HEAD_LIST_RE = re.compile(r"^\s*\d+\s*-\s*\d+(\s*,\s*\d+\s*-\s*\d+)*\s*$")

AVAILABLE_CONFIGS = {
    "qwen3_4b_nq": "qwen3_4b_nq.json",
    "qwen3_4b_bright_pro": "qwen3_4b_bright_pro.json",
    "llama3_8b_nq": "llama3_8b_nq.json",
    "llama3_8b_bright_pro": "llama3_8b_bright_pro.json",
    "smollm3_3b_nq": "smollm3_3b_nq.json",
    "smollm3_3b_bright_pro": "smollm3_3b_bright_pro.json",
}


def parse_heads(
    heads: Union[str, Sequence[Sequence[int]], Path],
    top_k: Optional[int] = None,
) -> List[HeadPair]:
    """Parse heads from a preset name, JSON path, 'L-H,L-H' string, or [(L, H), ...] list."""
    if isinstance(heads, Path):
        return load_head_config(heads, top_k=top_k)

    if isinstance(heads, str):
        if _HEAD_LIST_RE.match(heads):
            parsed: List[HeadPair] = []
            for token in heads.split(","):
                layer_str, head_str = token.strip().split("-")
                parsed.append((int(layer_str), int(head_str)))
            return parsed[:top_k] if top_k is not None else parsed
        return load_head_config(heads, top_k=top_k)

    parsed = [(int(item[0]), int(item[1])) for item in heads]
    return parsed[:top_k] if top_k is not None else parsed


def load_head_config(
    config: Union[str, Path], top_k: Optional[int] = None
) -> List[HeadPair]:
    """Load selected (layer, head) pairs from a bundled preset name or JSON file."""
    if isinstance(config, str) and config in AVAILABLE_CONFIGS:
        resource = files("ovhead").joinpath("configs", AVAILABLE_CONFIGS[config])
        payload = json.loads(resource.read_text(encoding="utf-8"))
        source_label = f"bundled preset '{config}'"
    else:
        path = Path(config)
        if not path.exists():
            raise FileNotFoundError(
                f"Head config not found: {config!r}. "
                f"Pass a valid JSON path, a 'L-H,L-H' string, or one of the bundled presets: "
                f"{sorted(AVAILABLE_CONFIGS)}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        source_label = str(path)

    if "top_heads" in payload:
        heads = [(int(l), int(h)) for l, h in payload["top_heads"]]
    elif "detection" in payload and "heads" in payload["detection"]:
        heads = [
            (int(e["layer"]), int(e["head"])) for e in payload["detection"]["heads"]
        ]
    elif "heads" in payload:
        heads = [(int(l), int(h)) for l, h in payload["heads"]]
    else:
        raise ValueError(f"Unrecognized head config schema in {source_label}")

    return heads[:top_k] if top_k is not None else heads
