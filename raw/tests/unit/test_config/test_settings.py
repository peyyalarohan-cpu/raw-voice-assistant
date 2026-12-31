"""Unit tests — Config: agent + browser sections (Agentic Core, Sub-project 1)."""
from __future__ import annotations

from raw.config.settings import AgentConfig, BrowserConfig, RawConfig, load_config


class TestAgentConfig:
    def test_defaults(self) -> None:
        cfg = AgentConfig()
        assert cfg.max_iterations == 15
        assert cfg.step_timeout_seconds == 60
        assert cfg.planner_enabled is True

    def test_root_config_has_agent_section(self) -> None:
        cfg = RawConfig()
        assert isinstance(cfg.agent, AgentConfig)


class TestBrowserConfig:
    def test_defaults(self) -> None:
        cfg = BrowserConfig()
        assert cfg.engine == "playwright"
        assert cfg.headless is True
        assert cfg.isolated is True
        assert cfg.nav_timeout_seconds == 30

    def test_root_config_has_browser_section(self) -> None:
        cfg = RawConfig()
        assert isinstance(cfg.browser, BrowserConfig)


class TestLoadDefaultYaml:
    def test_default_yaml_loads_agent_and_browser_sections(self) -> None:
        # The shipped default.yaml must declare these sections explicitly
        # (not merely fall back to model defaults) so operators can find and
        # tune them in one place.
        config = load_config()
        assert config.agent.max_iterations > 0
        assert config.browser.isolated is True
