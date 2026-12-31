"""
RAW Action Classifier.
Every action must be classified as SAFE, SENSITIVE, or CRITICAL before execution.
"""
from __future__ import annotations

import re
from enum import Enum


class RiskLevel(str, Enum):
    SAFE = "SAFE"
    SENSITIVE = "SENSITIVE"
    CRITICAL = "CRITICAL"


# Keywords that trigger each risk level
_CRITICAL_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bgit\s+push\s+(-f|--force)\b",
    r"\bdrop\s+(database|table|schema)\b",
    r"\btruncate\s+table\b",
    r"\bdelete\s+all\s+files\b",
    r"\bdestroy\s+environment\b",
    r"\bformat\s+disk\b",
    r"\bmkfs\b",
    r"\breset\s+--hard\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bforce\s+push\b",
    r"\bmerge\s+pull\s+request\b",
    r"\bprod(uction)?\s+deploy\b",
]

_SENSITIVE_PATTERNS = [
    r"\bwrite\b",
    r"\bmodif(y|ied|ying)\b",
    r"\bedit\b",
    r"\bcreate\s+file\b",
    r"\bgit\s+commit\b",
    r"\bgit\s+branch\b",
    r"\bgenerate\s+(code|tests?|implementation)\b",
    r"\bimplement\b",
    r"\brefactor\b",
    r"\bfix\b",
    r"\bupdate\b",
]

_SAFE_PATTERNS = [
    r"\bread\b",
    r"\banalyze\b",
    r"\breview\b",
    r"\bsearch\b",
    r"\bexplain\b",
    r"\blist\b",
    r"\bshow\b",
    r"\bsummarize\b",
    r"\bgit\s+status\b",
    r"\bgit\s+diff\b",
    r"\bgit\s+log\b",
]

_CRITICAL_RE = [re.compile(p, re.IGNORECASE) for p in _CRITICAL_PATTERNS]
_SENSITIVE_RE = [re.compile(p, re.IGNORECASE) for p in _SENSITIVE_PATTERNS]
_SAFE_RE = [re.compile(p, re.IGNORECASE) for p in _SAFE_PATTERNS]


class ActionClassifier:
    """Classify a natural language command or action string by risk level."""

    def __init__(self, extra_critical: list[str] | None = None) -> None:
        self._extra_critical = [
            re.compile(re.escape(p), re.IGNORECASE) for p in (extra_critical or [])
        ]

    def classify(self, text: str) -> RiskLevel:
        """Return the risk level of the given text."""
        # Critical takes highest precedence
        if any(p.search(text) for p in _CRITICAL_RE):
            return RiskLevel.CRITICAL
        if any(p.search(text) for p in self._extra_critical):
            return RiskLevel.CRITICAL
        if any(p.search(text) for p in _SENSITIVE_RE):
            return RiskLevel.SENSITIVE
        # Default to SAFE if no pattern matches
        return RiskLevel.SAFE

    def is_critical(self, text: str) -> bool:
        return self.classify(text) == RiskLevel.CRITICAL

    def is_sensitive(self, text: str) -> bool:
        return self.classify(text) == RiskLevel.SENSITIVE

    def is_safe(self, text: str) -> bool:
        return self.classify(text) == RiskLevel.SAFE
