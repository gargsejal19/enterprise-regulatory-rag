import re


def chunk_fixed_size(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    chunks, start = [], 0
    while start < len(clean):
        chunks.append(clean[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def chunk_recursive(text: str, max_size: int = 500) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks = []
    for para in paragraphs:
        if len(para) <= max_size:
            chunks.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            current = ""
            for s in sentences:
                if len(current) + len(s) + 1 <= max_size:
                    current = f"{current} {s}".strip()
                else:
                    if current:
                        chunks.append(current)
                    current = s
            if current:
                chunks.append(current)
    return chunks


def chunk_by_heading(text: str, max_size: int = 600) -> list[str]:
    raw_sections = [s.strip() for s in text.split("\n# ") if s.strip()]
    chunks = []
    for sec in raw_sections:
        sec_text = sec if sec.startswith("# ") else "# " + sec
        lines = sec_text.split("\n", 1)
        heading = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        if len(sec_text) <= max_size:
            chunks.append(sec_text)
        else:
            sub_chunks = chunk_recursive(body, max_size=max_size - len(heading) - 2)
            for sub in sub_chunks:
                chunks.append(f"{heading}\n{sub}")
    return chunks


def chunk_by_clause(text: str, max_size: int = 600) -> list[str]:
    if "\n# " in text or text.lstrip().startswith("# "):
        return chunk_by_heading(text, max_size=max_size)
    sections = re.split(r"(?=\n?(?:Section|Clause|Para(?:graph)?)\s+\d+[\.\d]*)", text.strip())
    chunks = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if len(sec) <= max_size:
            chunks.append(sec)
        else:
            first_line = sec.splitlines()[0]
            sub_chunks = chunk_recursive(sec, max_size=max_size - len(first_line) - 2)
            for sub in sub_chunks:
                prefixed = sub if sub.startswith(first_line) else f"{first_line}\n{sub}"
                chunks.append(prefixed)
    return chunks

def chunk_auto(text: str, max_size: int = 500, overlap: int = 80) -> tuple[list[str], str]:
    """Automatically selects the best chunking strategy based on document structure."""
    has_headings = bool(
        re.search(r"(?:^|\n)(?:#+\s+|(?:Section|Clause|Para(?:graph)?)\s+\d+[\.\d]*)", text)
    )
    if has_headings:
        return chunk_by_clause(text, max_size=max_size), "clause"
    if "\n\n" in text or ". " in text:
        return chunk_recursive(text, max_size=max_size), "recursive"
    return chunk_fixed_size(text, chunk_size=max_size, overlap=overlap), "fixed"