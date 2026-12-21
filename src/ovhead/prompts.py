"""Prompt templates and content-token filtering for OVHead."""

import re
from typing import List, Tuple

INST_OVHEAD = (
    "Please identify the specific information in the paragraphs above that answers "
    "the following query. Respond with a concise factual summary in one sentence, "
    "without citations, document numbers, quotation marks, or formatting.\nQuery: "
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "for", "from", "had",
    "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how",
    "however", "i", "if", "in", "into", "is", "it", "its", "may", "might",
    "more", "most", "must", "my", "no", "not", "of", "on", "or", "other",
    "our", "out", "over", "she", "should", "so", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "who", "whom", "why", "will",
    "with", "would", "yes", "you", "your",
    "based", "according", "paragraphs", "paragraph", "documents", "document",
    "query", "answer", "evidence", "information", "following", "above",
    "also", "therefore", "specifically", "generally", "include", "including",
    "related", "likely", "show", "shown", "potential", "associated",
}


def is_content_token(tok_str: str) -> bool:
    """Return True if a decoded token carries non-stopword lexical content."""
    clean = re.sub(r"[^a-z0-9]+", "", tok_str.lower())
    return len(clean) >= 2 and clean not in STOPWORDS


def truncate_text_by_words(text: str, max_words: int) -> str:
    """Truncate a passage to max_words space-separated tokens (matching paper preprocessing)."""
    text = text.strip()
    if max_words > 0:
        return " ".join(text.split(" ")[:max_words])
    return text


class OVHeadPromptBuilder:
    """Builds [D; q], [D; 'N/A'], and empty-context [q] prompts matching the paper."""

    def __init__(
        self,
        tokenizer,
        max_doc_tokens: int = 0,
        truncate_words: int = 400,
        query_instruction: str = INST_OVHEAD,
        chat_format: str = "auto",
    ):
        self.tokenizer = tokenizer
        self.max_doc_tokens = max_doc_tokens
        self.truncate_words = truncate_words
        self.query_instruction = query_instruction
        self.chat_format = self._resolve_chat_format(tokenizer, chat_format)

    @staticmethod
    def _resolve_chat_format(tokenizer, chat_format: str) -> str:
        if chat_format != "auto":
            return chat_format
        model_name = getattr(tokenizer, "name_or_path", "").lower()
        if "qwen" in model_name:
            return "qwen"
        if "smollm3" in model_name:
            return "smollm3"
        if "phi" in model_name:
            return "phi"
        if "llama" in model_name:
            return "llama"
        if getattr(tokenizer, "chat_template", None):
            return "chat_template"
        return "llama"

    def empty_user_prefix(self) -> str:
        """Return the chat header before user content (used for empty-context pass)."""
        if self.chat_format == "qwen":
            return "<|im_start|>user\n"
        if self.chat_format == "smollm3":
            return "<|im_start|>system\n/no_think<|im_end|>\n<|im_start|>user\n"
        if self.chat_format == "phi":
            return "<|user|>"
        if self.chat_format == "chat_template":
            marker = "__OVHEAD_CONTENT__"
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": marker}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return rendered.split(marker)[0]
        return "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"

    def user_prefix(self) -> str:
        """Return the chat header plus the passage block intro."""
        return self.empty_user_prefix() + "Here are some paragraphs:\n\n"

    def assistant_tail(self) -> str:
        """Return the assistant turn boundary after the user query."""
        if self.chat_format == "qwen":
            return "<|im_end|>\n<|im_start|>assistant\n"
        if self.chat_format == "smollm3":
            return "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        if self.chat_format == "phi":
            return "<|end|><|assistant|>"
        if self.chat_format == "chat_template":
            marker = "__OVHEAD_CONTENT__"
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": marker}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return rendered.split(marker)[1]
        return "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

    def encode(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def build_doc_prefix(
        self, documents: List[str]
    ) -> Tuple[List[int], List[Tuple[int, int]]]:
        """Encode the shared passage prefix and return (token_ids, doc_spans)."""
        ids = self.encode(self.user_prefix())
        spans: List[Tuple[int, int]] = []
        for index, raw_text in enumerate(documents, start=1):
            text = truncate_text_by_words(raw_text, self.truncate_words)
            ids.extend(self.encode(f"[document {index}] "))
            content_ids = self.encode(text)
            if self.max_doc_tokens > 0:
                content_ids = content_ids[: self.max_doc_tokens]
            start = len(ids)
            ids.extend(content_ids)
            spans.append((start, len(ids)))
            ids.extend(self.encode("\n\n"))
        return ids, spans

    def build_suffix(self, query_text: str) -> List[int]:
        """Encode the instruction, query text, and assistant turn tail."""
        return (
            self.encode(self.query_instruction)
            + self.encode(query_text)
            + self.encode(self.assistant_tail())
        )
