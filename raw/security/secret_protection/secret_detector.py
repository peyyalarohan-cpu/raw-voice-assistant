"""
RAW Secret Detector.
Scans text for secrets, masks them before logging or speaking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class SecretMatch:
    pattern_name: str
    start: int
    end: int
    matched_text: str


# Default built-in patterns
_DEFAULT_PATTERNS: list[tuple[str, str]] = [
    ("aws_access_key", r"AKIA[0-9A-Z]{16}"),
    ("aws_secret_key", r"(?i)aws.{0,20}secret.{0,20}[=:]\s*[A-Za-z0-9/+=]{40}"),
    ("generic_api_key", r"(?i)(api[_-]?key|apikey)\s*[=:]\s*[\"']?[A-Za-z0-9_\-]{16,}"),
    (
        "generic_token",
        r"(?i)(token|secret|password|passwd|pwd)\s*[=:]\s*[\"']?[A-Za-z0-9_\-!@#$%^&*]{8,}",
    ),
    ("private_key_header", r"-----BEGIN (RSA|EC|OPENSSH|PGP) PRIVATE KEY-----"),
    ("github_token", r"gh[pousr]_[A-Za-z0-9]{36}"),
    ("jwt_token", r"eyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"),
]


class SecretDetector:
    """Detect and mask secrets in text."""

    def __init__(
        self,
        extra_patterns: list[tuple[str, str]] | None = None,
        mask_char: str = "█",
    ) -> None:
        self._mask_char = mask_char
        patterns = _DEFAULT_PATTERNS + (extra_patterns or [])
        self._compiled = [
            (name, re.compile(pattern)) for name, pattern in patterns
        ]

    def scan(self, text: str) -> list[SecretMatch]:
        """Return all secret matches found in text."""
        matches: list[SecretMatch] = []
        for name, pattern in self._compiled:
            for m in pattern.finditer(text):
                matches.append(
                    SecretMatch(
                        pattern_name=name,
                        start=m.start(),
                        end=m.end(),
                        matched_text=m.group(),
                    )
                )
        return sorted(matches, key=lambda m: m.start)

    def mask(self, text: str) -> str:
        """Return text with all secrets replaced by mask characters."""
        matches = self.scan(text)
        if not matches:
            return text

        result = []
        cursor = 0
        for match in matches:
            result.append(text[cursor : match.start])
            result.append(self._mask_char * len(match.matched_text))
            cursor = match.end
        result.append(text[cursor:])
        return "".join(result)

    def contains_secret(self, text: str) -> bool:
        return bool(self.scan(text))

    def safe_for_speech(self, text: str) -> str:
        """Mask secrets and return a version safe to speak aloud."""
        return self.mask(text)
