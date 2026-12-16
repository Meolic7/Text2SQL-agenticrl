"""Tokenize multi-turn conversations with loss only on assistant tokens (incl. the closing eos)."""

from __future__ import annotations

from text2sql_rl.rollout.agent_loop import ChatFormatter, TemplateMismatchError

IGNORE = -100


def tokenize_conversation(fmt: ChatFormatter, messages: list[dict], max_len: int | None = None) -> dict | None:
    """Returns {"input_ids", "labels"} or None when the conversation exceeds max_len."""
    ids: list[int] = []
    labels: list[int] = []
    cursor = ""
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = fmt.render(messages[:i], add_generation_prompt=True)
        full = fmt.render(messages[: i + 1], add_generation_prompt=False)
        if not prefix.startswith(cursor) or not full.startswith(prefix):
            raise TemplateMismatchError(f"template not prefix-stable at message {i}")
        ctx_piece = prefix[len(cursor):]
        asst_piece = full[len(prefix):]
        k = asst_piece.find(fmt.eos_text)
        lab_piece, rest = (asst_piece[: k + len(fmt.eos_text)], asst_piece[k + len(fmt.eos_text):]) \
            if k >= 0 else (asst_piece, "")

        for text, train in ((ctx_piece, False), (lab_piece, True), (rest, False)):
            if not text:
                continue
            t = fmt.encode(text)
            ids += t
            labels += t if train else [IGNORE] * len(t)
        cursor = full
    if not ids or all(x == IGNORE for x in labels):
        return None
    if max_len is not None and len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": labels}
