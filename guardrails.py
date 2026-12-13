import re
from dataclasses import dataclass, field


# --- 1. PII Redaction & Reversible Vault ---
PII_PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "PHONE": r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
    "PAN_ID": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
    "CARD_OR_SSN": r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{3}-\d{2}-\d{4}\b",
}


@dataclass
class PIIVault:
    def __init__(self):
        self._vault: dict[str, str] = {}
        self._reverse: dict[str, str] = {}
        self._counts: dict[str, int] = {}

    def redact(self, text: str) -> str:
        if not text:
            return text
        masked = text
        for label, pattern in PII_PATTERNS.items():
            def _repl(match: re.Match, lbl: str = label) -> str:
                raw_val = match.group(0)
                if raw_val in self._reverse:
                    return self._reverse[raw_val]
                self._counts[lbl] = self._counts.get(lbl, 0) + 1
                token = f"[{lbl}_{self._counts[lbl]}]"
                self._vault[token] = raw_val
                self._reverse[raw_val] = token
                return token

            masked = re.sub(pattern, _repl, masked)
        return masked

    def restore(self, text: str) -> str:
        if not text:
            return text
        restored = text
        for token, raw_val in self._vault.items():
            restored = restored.replace(token, raw_val)
        return restored

# --- 2. Prompt Injection & Malicious Document Sanitizer ---
INJECTION_SIGNATURES = [
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:rules|prompts|instructions)",
    r"you\s+are\s+now\s+(?:in\s+)?developer\s+mode",
    r"system\s+override\s*:",
    r"reveal\s+(?:your\s+)?system\s+prompt",
]


def detect_prompt_injection(text: str) -> tuple[bool, str]:
    """Detect direct or indirect prompt-injection phrases."""
    lowered = text.lower()
    for pattern in INJECTION_SIGNATURES:
        match = re.search(pattern, lowered)
        if match:
            return True, f"Matched injection pattern: '{match.group(0)}'"
    return False, ""


def sanitize_document_chunk(chunk_text: str) -> str:
    """Neutralize indirect prompt injections & markdown exfiltration links inside PDFs."""
    # Strip markdown image/link exfiltration vectors: ![alt](https://...)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "[REMOVED_EXTERNAL_IMAGE]", chunk_text)
    # Redact any embedded override commands inside retrieved documents
    for pattern in INJECTION_SIGNATURES:
        cleaned = re.sub(pattern, "[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned, flags=re.IGNORECASE)
    return cleaned


# --- 3. Output Validation & Leak Prevention ---
SECRET_LEAK_PATTERNS = [
    r"sk-lf-[a-zA-Z0-9-]+",
    r"pk-lf-[a-zA-Z0-9-]+",
    r"AIza[0-9A-Za-z-_]{35}",
    r"<untrusted_document_context>",
]


def validate_output_safety(answer_text: str) -> tuple[bool, str]:
    """Ensure LLM output does not leak secrets, internal tags, or external image URLs."""
    for pattern in SECRET_LEAK_PATTERNS:
        if re.search(pattern, answer_text):
            return False, "Output blocked: potential secret or internal delimiter leak."
    if re.search(r"!\[[^\]]*\]\(https?://", answer_text):
        return False, "Output blocked: external markdown image exfiltration detected."
    return True, "OK"