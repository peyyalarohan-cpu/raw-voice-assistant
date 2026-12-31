"""Unit tests — Secret Detector."""
import pytest
from raw.security.secret_protection.secret_detector import SecretDetector


@pytest.fixture
def detector() -> SecretDetector:
    return SecretDetector()


class TestSecretDetector:
    def test_detects_aws_access_key(self, detector):
        text = "Using key AKIAIOSFODNN7EXAMPLE for access"
        assert detector.contains_secret(text)

    def test_detects_generic_api_key(self, detector):
        text = "api_key=abc123def456ghi789jkl"
        assert detector.contains_secret(text)

    def test_detects_password(self, detector):
        text = "password=SuperSecret123!"
        assert detector.contains_secret(text)

    def test_masks_aws_key(self, detector):
        text = "key=AKIAIOSFODNN7EXAMPLE"
        masked = detector.mask(text)
        assert "AKIAIOSFODNN7EXAMPLE" not in masked
        assert "█" in masked

    def test_clean_text_passes_through(self, detector):
        text = "Review the CoverageLimitationCodeService implementation"
        assert not detector.contains_secret(text)
        assert detector.mask(text) == text

    def test_private_key_header_detected(self, detector):
        text = "-----BEGIN RSA PRIVATE KEY-----\nMIIE..."
        assert detector.contains_secret(text)

    def test_github_token_detected(self, detector):
        text = ("token: ghp_" + "x" * 38 + "")
        assert detector.contains_secret(text)

    def test_scan_returns_all_matches(self, detector):
        text = "api_key=abc123def456ghi789jkl and password=MyPass123"
        matches = detector.scan(text)
        assert len(matches) >= 1

    def test_safe_for_speech_masks_secrets(self, detector):
        text = ("your token is ghp_" + "x" * 38 + "")
        safe = detector.safe_for_speech(text)
        assert "ghp_" not in safe
