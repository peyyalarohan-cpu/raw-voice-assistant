"""Unit tests — Action Classifier."""
import pytest
from raw.security.permissions.classifier import ActionClassifier, RiskLevel


@pytest.fixture
def classifier() -> ActionClassifier:
    return ActionClassifier()


class TestActionClassifier:
    def test_read_file_is_safe(self, classifier):
        assert classifier.classify("read the main.py file") == RiskLevel.SAFE

    def test_analyze_is_safe(self, classifier):
        assert classifier.classify("analyze this codebase") == RiskLevel.SAFE

    def test_review_is_safe(self, classifier):
        assert classifier.classify("review my CoverageLimitationCodeService") == RiskLevel.SAFE

    def test_git_status_is_safe(self, classifier):
        assert classifier.classify("git status") == RiskLevel.SAFE

    def test_git_diff_is_safe(self, classifier):
        assert classifier.classify("git diff main.py") == RiskLevel.SAFE

    def test_modify_file_is_sensitive(self, classifier):
        assert classifier.classify("modify the service implementation") == RiskLevel.SENSITIVE

    def test_git_commit_is_sensitive(self, classifier):
        assert classifier.classify("git commit my changes") == RiskLevel.SENSITIVE

    def test_implement_is_sensitive(self, classifier):
        assert classifier.classify("implement the three improvements") == RiskLevel.SENSITIVE

    def test_rm_rf_is_critical(self, classifier):
        assert classifier.classify("rm -rf ./dist") == RiskLevel.CRITICAL

    def test_force_push_is_critical(self, classifier):
        assert classifier.classify("git push --force origin main") == RiskLevel.CRITICAL

    def test_drop_database_is_critical(self, classifier):
        assert classifier.classify("drop database production") == RiskLevel.CRITICAL

    def test_truncate_table_is_critical(self, classifier):
        assert classifier.classify("truncate table users") == RiskLevel.CRITICAL

    def test_extra_critical_patterns(self):
        clf = ActionClassifier(extra_critical=["deploy to production"])
        assert clf.classify("deploy to production now") == RiskLevel.CRITICAL

    def test_is_critical_helper(self, classifier):
        assert classifier.is_critical("rm -rf /")

    def test_is_safe_helper(self, classifier):
        assert classifier.is_safe("show me the files")

    def test_default_is_safe_when_no_match(self, classifier):
        assert classifier.classify("hello world") == RiskLevel.SAFE
