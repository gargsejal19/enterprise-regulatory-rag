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
    mapping: dict[str, str] = field(default_factory=dict)

    def redact(self, text: str) -> str:
        """Replace PII with reversible tokens like [EMAIL_1] before sending to LLM."""
        redacted = text
        for entity_type, pattern in PII_PATTERNS.items():
            counter = 1

            def _replace(match: re.Match) -> str:
                nonlocal counter
                raw_val = match.group(0)
                placeholder = f"[{entity_type}_{counter}]"
                self.mapping[placeholder] = raw_val
                counter += 1
                return placeholder

            redacted = re.sub(pattern, _replace, redacted)
        return redacted

    def restore(self, text: str) -> str:
        """Re-hydrate placeholders in the final response for authorized callers."""
        restored = text
        for placeholder, original_val in self.mapping.items():
            restored = restored.replace(placeholder, original_val)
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