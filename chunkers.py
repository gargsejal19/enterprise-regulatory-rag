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


def chunk_by_clause(text: str, max_size: int = 1000, overlap: int = 150) -> list[str]:
    """Splits regulatory text on numbered/lettered clauses while bounding chunk size."""
    clause_pattern = re.compile(
        r"(?=(?:^|\n)\s*(?:\d+(?:\.\d+)*\.|\([a-z0-9]+\)|Section\s+\d+|Clause\s+\d+|Rule\s+\d+)\s+)",
        re.IGNORECASE,
    )
    sections = [s.strip() for s in clause_pattern.split(text) if s and s.strip()]
    if not sections:
        return chunk_recursive(text, max_size=max_size)

    chunks: list[str] = []
    for section in sections:
        if len(section) <= max_size:
            chunks.append(section)
            continue

        lines = section.splitlines()
        header = lines[0].strip()
        body = "\n".join(lines[1:]).strip()

        # If the first line/heading itself is >= max_size (or leaves < 200 chars for body),
        # split the whole section cleanly with chunk_recursive instead of passing a negative budget.
        remaining_budget = max_size - len(header) - 1
        if remaining_budget < 200 or not body:
            chunks.extend(chunk_recursive(section, max_size=max_size))
        else:
            sub_chunks = chunk_recursive(body, max_size=remaining_budget)
            for sub in sub_chunks:
                chunks.append(f"{header}\n{sub}".strip())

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