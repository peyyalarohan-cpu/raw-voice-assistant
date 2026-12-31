"""
RAW Memory Engine — Conversation history and workspace state manager.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import select, update, func
from sqlalchemy.ext.asyncio import AsyncSession

from raw.memory.persistence.database import Database
from raw.memory.persistence.models import (
    ApprovalRecord,
    CommandHistory,
    ConversationMessage,
    ConversationSession,
    WorkspaceState,
    UserPreference,
)


class MemoryManager:
    """High-level API for all RAW memory operations."""

    def __init__(self, db: Database, max_history: int = 50, max_commands: int = 100) -> None:
        self._db = db
        self._max_history = max_history
        self._max_commands = max_commands

    # ── Workspace ─────────────────────────────────────────────────────────────

    async def get_workspace(self) -> dict[str, str | None]:
        async with self._db.session() as session:
            result = await session.execute(
                select(WorkspaceState).order_by(WorkspaceState.id.desc()).limit(1)
            )
            row = result.scalar_one_or_none()
            if row is None:
                return {"workspace_path": None, "repository_path": None, "current_branch": None}
            return {
                "workspace_path": row.workspace_path,
                "repository_path": row.repository_path,
                "current_branch": row.current_branch,
            }

    async def set_workspace(
        self,
        workspace_path: str | None = None,
        repository_path: str | None = None,
        current_branch: str | None = None,
    ) -> None:
        async with self._db.session() as session:
            result = await session.execute(
                select(WorkspaceState).order_by(WorkspaceState.id.desc()).limit(1)
            )
            row = result.scalar_one_or_none()
            if row is None:
                row = WorkspaceState()
                session.add(row)
            if workspace_path is not None:
                row.workspace_path = workspace_path
            if repository_path is not None:
                row.repository_path = repository_path
            if current_branch is not None:
                row.current_branch = current_branch
            await session.commit()

    # ── Preferences ───────────────────────────────────────────────────────────

    async def get_preference(self, key: str, default: str = "") -> str:
        async with self._db.session() as session:
            result = await session.execute(
                select(UserPreference).where(UserPreference.key == key)
            )
            row = result.scalar_one_or_none()
            return row.value if row else default

    async def set_preference(self, key: str, value: str) -> None:
        async with self._db.session() as session:
            result = await session.execute(
                select(UserPreference).where(UserPreference.key == key)
            )
            row = result.scalar_one_or_none()
            if row is None:
                row = UserPreference(key=key, value=value)
                session.add(row)
            else:
                row.value = value
            await session.commit()

    # ── Sessions ──────────────────────────────────────────────────────────────

    async def start_session(self, workspace_path: str | None = None) -> str:
        session_id = str(uuid.uuid4())
        async with self._db.session() as session:
            s = ConversationSession(
                session_id=session_id,
                workspace_path=workspace_path,
            )
            session.add(s)
            await session.commit()
        return session_id

    async def end_session(self, session_id: str) -> None:
        async with self._db.session() as session:
            await session.execute(
                update(ConversationSession)
                .where(ConversationSession.session_id == session_id)
                .values(ended_at=datetime.utcnow())
            )
            await session.commit()

    # ── Messages ──────────────────────────────────────────────────────────────

    async def add_message(self, session_id: str, role: str, content: str) -> None:
        async with self._db.session() as session:
            msg = ConversationMessage(
                session_id=session_id, role=role, content=content
            )
            session.add(msg)
            # Increment message count
            await session.execute(
                update(ConversationSession)
                .where(ConversationSession.session_id == session_id)
                .values(message_count=ConversationSession.message_count + 1)
            )
            await session.commit()

    async def get_messages(
        self, session_id: str, limit: int | None = None
    ) -> list[dict[str, str]]:
        lim = limit or self._max_history
        async with self._db.session() as session:
            result = await session.execute(
                select(ConversationMessage)
                .where(ConversationMessage.session_id == session_id)
                .order_by(ConversationMessage.timestamp.asc())
                .limit(lim)
            )
            rows = result.scalars().all()
            return [{"role": r.role, "content": r.content} for r in rows]

    # ── Approvals ─────────────────────────────────────────────────────────────

    async def record_approval(
        self,
        approval_id: str,
        action: str,
        risk_level: str,
        granted: bool,
        requested_at: datetime,
    ) -> None:
        async with self._db.session() as session:
            record = ApprovalRecord(
                approval_id=approval_id,
                action=action,
                risk_level=risk_level,
                granted=granted,
                requested_at=requested_at,
            )
            session.add(record)
            await session.commit()

    # ── Commands ──────────────────────────────────────────────────────────────

    async def record_command(self, command: str) -> None:
        async with self._db.session() as session:
            result = await session.execute(
                select(CommandHistory).where(CommandHistory.command == command)
            )
            row = result.scalar_one_or_none()
            if row is None:
                session.add(CommandHistory(command=command))
            else:
                row.use_count += 1
            await session.commit()

    async def get_frequent_commands(self, n: int = 10) -> list[str]:
        async with self._db.session() as session:
            result = await session.execute(
                select(CommandHistory)
                .order_by(CommandHistory.use_count.desc())
                .limit(n)
            )
            return [r.command for r in result.scalars().all()]
