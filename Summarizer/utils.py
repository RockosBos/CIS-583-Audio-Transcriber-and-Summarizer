import re

def chunk_text(text, tok, max_tokens=480, min_tokens=60):
    """Split on sentence boundaries, and merge a tiny final chunk into the previous one."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current, current_len = [], [], 0

    for s in sentences:
        n = len(tok(s, add_special_tokens=False).input_ids)
        if current and current_len + n > max_tokens:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(s)
        current_len += n

    if current:
        tail = " ".join(current)
        if chunks and current_len < min_tokens:
            chunks[-1] += " " + tail   # merge short tail
        else:
            chunks.append(tail)
    return chunks