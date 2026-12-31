"""Unit tests — Audit Logger (hash chain integrity)."""
import json
import pytest
from pathlib import Path

from raw.audit.audit_logger import AuditLogger, AuditResult, ChainIntegrityError


@pytest.fixture
async def audit(tmp_path) -> AuditLogger:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    await logger.initialize()
    return logger


class TestAuditLogger:
    async def test_log_creates_entry(self, audit, tmp_path):
        await audit.log(user_command="read file", result=AuditResult.SUCCESS)
        entries = await audit.recent(10)
        assert len(entries) == 1
        assert entries[0]["user_command"] == "read file"

    async def test_chain_anchored_to_genesis(self, audit, tmp_path):
        await audit.log(user_command="review code", result=AuditResult.SUCCESS)
        entries = await audit.recent(1)
        assert entries[0]["previous_hash"] == AuditLogger.GENESIS_HASH

    async def test_chain_links_correctly(self, audit):
        e1 = await audit.log(user_command="first", result=AuditResult.SUCCESS)
        e2 = await audit.log(user_command="second", result=AuditResult.SUCCESS)
        assert e2.previous_hash == e1.entry_hash

    async def test_verify_chain_passes_on_clean_log(self, audit):
        await audit.log(user_command="cmd1", result=AuditResult.SUCCESS)
        await audit.log(user_command="cmd2", result=AuditResult.SUCCESS)
        result = await audit.verify_chain()
        assert result is True

    async def test_tampered_log_fails_verification(self, audit, tmp_path):
        await audit.log(user_command="real command", result=AuditResult.SUCCESS)

        log_path = tmp_path / "audit.jsonl"
        lines = log_path.read_text().strip().split("\n")
        data = json.loads(lines[0])
        data["user_command"] = "TAMPERED"  # Modify content without updating hash
        log_path.write_text(json.dumps(data) + "\n")

        fresh = AuditLogger(log_path)
        with pytest.raises(ChainIntegrityError):
            await fresh.verify_chain()

    async def test_all_required_fields_present(self, audit):
        await audit.log(
            user_command="git commit",
            workspace="/project",
            tool="git",
            risk_level="SENSITIVE",
            approval_status="granted",
            result=AuditResult.SUCCESS,
        )
        entries = await audit.recent(1)
        e = entries[0]
        for field in ["entry_id", "timestamp", "user_command", "workspace",
                      "tool", "risk_level", "approval_status", "result",
                      "previous_hash", "entry_hash"]:
            assert field in e, f"Missing field: {field}"

    async def test_recent_returns_last_n(self, audit):
        for i in range(5):
            await audit.log(user_command=f"cmd{i}", result=AuditResult.SUCCESS)
        entries = await audit.recent(3)
        assert len(entries) == 3
        assert entries[-1]["user_command"] == "cmd4"

    async def test_log_records_tool_args_and_session_id(self, audit):
        await audit.log(
            user_command="browser.navigate",
            tool="browser",
            tool_args={"url": "https://example.com"},
            session_id="sess-123",
            result=AuditResult.SUCCESS,
        )
        entries = await audit.recent(1)
        assert entries[0]["tool_args"] == {"url": "https://example.com"}
        assert entries[0]["session_id"] == "sess-123"

    async def test_tool_args_defaults_to_empty_dict(self, audit):
        await audit.log(user_command="cmd", result=AuditResult.SUCCESS)
        entries = await audit.recent(1)
        assert entries[0]["tool_args"] == {}

    async def test_session_id_defaults_to_empty_string(self, audit):
        await audit.log(user_command="cmd", result=AuditResult.SUCCESS)
        entries = await audit.recent(1)
        assert entries[0]["session_id"] == ""

    async def test_tampered_tool_args_fail_verification(self, audit, tmp_path):
        # Proves tool_args is actually covered by the hash chain, not just stored.
        await audit.log(
            user_command="filesystem.write",
            tool="filesystem",
            tool_args={"path": "notes.txt"},
            session_id="sess-1",
            result=AuditResult.SUCCESS,
        )

        log_path = tmp_path / "audit.jsonl"
        lines = log_path.read_text().strip().split("\n")
        data = json.loads(lines[0])
        data["tool_args"] = {"path": "TAMPERED"}
        log_path.write_text(json.dumps(data) + "\n")

        fresh = AuditLogger(log_path)
        with pytest.raises(ChainIntegrityError):
            await fresh.verify_chain()


class TestRecentInMemoryCache:
    """recent() must be backed by an in-memory cache, not a fresh disk read
    each time — a UI polling it every few seconds must not re-read/re-parse
    a growing file on every tick."""

    async def test_recent_does_not_re_read_disk_after_log(self, audit, tmp_path):
        await audit.log(user_command="cmd1", result=AuditResult.SUCCESS)
        await audit.log(user_command="cmd2", result=AuditResult.SUCCESS)

        # If recent() re-read the file, this would corrupt what it returns.
        # A cache-backed recent() must be unaffected.
        (tmp_path / "audit.jsonl").write_text("not valid json at all\n")

        entries = await audit.recent(10)
        assert len(entries) == 2
        assert entries[-1]["user_command"] == "cmd2"

    async def test_initialize_reads_the_file_only_once(self, tmp_path):
        log_path = tmp_path / "audit.jsonl"
        seed = AuditLogger(log_path)
        await seed.initialize()
        await seed.log(user_command="pre-existing", result=AuditResult.SUCCESS)

        fresh = AuditLogger(log_path)
        read_calls = 0
        original_read_all = fresh._read_all

        async def counting_read_all():
            nonlocal read_calls
            read_calls += 1
            return await original_read_all()

        fresh._read_all = counting_read_all
        await fresh.initialize()

        assert read_calls == 1

    async def test_initialize_seeds_cache_from_existing_file(self, tmp_path):
        log_path = tmp_path / "audit.jsonl"
        seed = AuditLogger(log_path)
        await seed.initialize()
        await seed.log(user_command="already on disk", result=AuditResult.SUCCESS)

        fresh = AuditLogger(log_path)
        await fresh.initialize()

        entries = await fresh.recent(10)
        assert len(entries) == 1
        assert entries[0]["user_command"] == "already on disk"


class TestReadAllTolerance:
    async def test_read_all_skips_malformed_lines(self, audit, tmp_path):
        await audit.log(user_command="good one", result=AuditResult.SUCCESS)
        log_path = tmp_path / "audit.jsonl"
        with open(log_path, "a") as f:
            f.write("{not valid json\n")  # simulates a torn/partial write

        entries = await audit._read_all()
        assert len(entries) == 1
        assert entries[0].user_command == "good one"
