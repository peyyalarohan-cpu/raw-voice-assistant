"""
RAW Configuration — Pydantic settings models loaded from YAML + environment.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ── Voice sub-models ──────────────────────────────────────────────────────────

class WakeWordConfig(BaseModel):
    engine: str = "openwakeword"
    phrase: str = "Hey RAW"
    sensitivity: float = Field(0.5, ge=0.0, le=1.0)
    # Number of consecutive 80 ms frames that must clear `sensitivity` before the
    # wake word fires. A real wake word sustains a high score across several
    # frames; transient noise spikes usually last one. >1 debounces false triggers.
    trigger_frames: int = Field(1, ge=1)
    model_path: Path | None = None  # Custom trained .onnx model; None = use `builtin_model`
    # Which pretrained OpenWakeWord model to use when model_path is None. These
    # ship with openwakeword and are trained on real speech, so they don't
    # false-trigger the way the synthetic custom model does. Options: hey_jarvis,
    # alexa, hey_mycroft, hey_rhasspy.
    builtin_model: str = "hey_jarvis"


class STTConfig(BaseModel):
    engine: str = "faster_whisper"
    model: str = "base.en"
    device: str = "cpu"
    confidence_threshold: float = Field(0.65, ge=0.0, le=1.0)
    language: str = "en"


class TTSConfig(BaseModel):
    engine: str = "piper"
    model: str = "en_US-lessac-medium"
    sample_rate: int = 22050
    cache_common_phrases: bool = True


class VADConfig(BaseModel):
    engine: str = "silero"
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    silence_duration_ms: int = 800
    min_speech_duration_ms: int = 250


class VoiceConfig(BaseModel):
    wake_word: WakeWordConfig = Field(default_factory=WakeWordConfig)
    speech_to_text: STTConfig = Field(default_factory=STTConfig)
    text_to_speech: TTSConfig = Field(default_factory=TTSConfig)
    voice_activity_detection: VADConfig = Field(default_factory=VADConfig)


# ── Conversation sub-models ───────────────────────────────────────────────────

class ConversationConfig(BaseModel):
    timeout_seconds: int = 30
    long_task_threshold_seconds: int = 15
    progress_interval_seconds: int = 10
    max_retries: int = 3


# ── Security sub-models ───────────────────────────────────────────────────────

class ApprovalConfig(BaseModel):
    sensitive_ttl_seconds: int = 60
    critical_ttl_seconds: int = 30
    critical_confirmation_phrase: str = "Confirm critical action"


class SecretPatternConfig(BaseModel):
    name: str
    regex: str


class SecretDetectionConfig(BaseModel):
    enabled: bool = True
    mask_character: str = "█"
    patterns: list[SecretPatternConfig] = Field(default_factory=list)


class WorkspaceSecurityConfig(BaseModel):
    allowed_dirs: list[str] = Field(default_factory=list)
    blocked_dirs: list[str] = Field(default_factory=list)


class SecurityConfig(BaseModel):
    approvals: ApprovalConfig = Field(default_factory=ApprovalConfig)
    workspace: WorkspaceSecurityConfig = Field(default_factory=WorkspaceSecurityConfig)
    secret_detection: SecretDetectionConfig = Field(default_factory=SecretDetectionConfig)
    dangerous_commands: list[str] = Field(default_factory=list)


# ── Memory sub-models ─────────────────────────────────────────────────────────

class MemoryConfig(BaseModel):
    db_path: Path = Path("raw/logs/raw.db")
    max_conversation_history: int = 50
    max_recent_commands: int = 100


# ── Claude sub-models ─────────────────────────────────────────────────────────

class ClaudeSDKConfig(BaseModel):
    model: str = "claude-sonnet-5"
    max_tokens: int = 8192
    # None = don't send the field at all. Some newer models 400 on an explicit
    # temperature ("temperature is deprecated for this model"), so it must be
    # opt-in per-model rather than always sent.
    temperature: float | None = None
    streaming: bool = True


class ClaudeCLIConfig(BaseModel):
    command: str = "claude"
    output_format: str = "json"
    timeout_seconds: int = 300


class ClaudeConfig(BaseModel):
    sdk: ClaudeSDKConfig = Field(default_factory=ClaudeSDKConfig)
    cli: ClaudeCLIConfig = Field(default_factory=ClaudeCLIConfig)


# ── Agent sub-models (Agentic Core: plan → act → observe loop) ────────────────

class AgentConfig(BaseModel):
    # Hard cap on observe→think→act iterations per command — bounds runaway
    # tool-use loops (e.g. a model that keeps calling tools without converging).
    max_iterations: int = Field(15, ge=1)
    # Per-step wall-clock budget (a single tool execute() call).
    step_timeout_seconds: int = Field(60, ge=1)
    planner_enabled: bool = True


# ── Browser sub-models (browser/web-research plugin) ──────────────────────────

class BrowserConfig(BaseModel):
    engine: str = "playwright"
    headless: bool = True
    # Isolated: a fresh browser context with no persisted profile/cookies — the
    # agent never touches the user's real logins/sessions. See CLAUDE.md-style
    # decision record in the Sub-project 1 design doc.
    isolated: bool = True
    nav_timeout_seconds: int = Field(30, ge=1)


# ── System sub-models (OS-level actions plugin) ───────────────────────────────

class SystemConfig(BaseModel):
    # Spoken app name -> executable/command. An unrecognized name is refused
    # outright, never attempted — see OSGuard.resolve_app.
    allowed_apps: dict[str, str] = Field(default_factory=dict)
    # Prefix allowlist for SystemTool's open_path action. Empty by default:
    # unlike workspace.allowed_dirs, an empty list here means the feature is
    # off, not unrestricted — see OSGuard.validate_path.
    allowed_paths: list[str] = Field(default_factory=list)
    media_control_enabled: bool = True
    window_control_enabled: bool = True
    # Names (from allowed_apps) that get BrowserTool automation attached to
    # them over CDP when launched — see SystemTool._launch_app /
    # BrowserSession.launch_and_attach.
    browser_apps: list[str] = Field(default_factory=lambda: ["chrome"])


# ── Root RAW config ───────────────────────────────────────────────────────────

class RawCoreConfig(BaseModel):
    env: str = "development"
    log_level: str = "INFO"
    log_dir: Path = Path("raw/logs")


class RawConfig(BaseModel):
    raw: RawCoreConfig = Field(default_factory=RawCoreConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    claude: ClaudeConfig = Field(default_factory=ClaudeConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    system: SystemConfig = Field(default_factory=SystemConfig)


# ── Environment settings (loaded from .env) ───────────────────────────────────

class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""
    anthropic_auth_token: str = ""
    raw_env: str = "development"
    raw_log_level: str = "INFO"


# ── Loader ────────────────────────────────────────────────────────────────────

def load_config(config_path: Path | None = None) -> RawConfig:
    """Load RAW config from YAML file, merging with environment overrides."""
    if config_path is None:
        config_path = Path(__file__).parent / "default.yaml"

    raw_data: dict[str, Any] = {}
    if config_path.exists():
        with open(config_path) as f:
            raw_data = yaml.safe_load(f) or {}

    config = RawConfig.model_validate(raw_data)

    # Apply env overrides
    env = EnvSettings()
    if env.raw_env:
        config.raw.env = env.raw_env
    if env.raw_log_level:
        config.raw.log_level = env.raw_log_level

    return config


# Singleton
_config: RawConfig | None = None


def get_config() -> RawConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def get_env_settings() -> EnvSettings:
    return EnvSettings()
