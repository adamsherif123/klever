"""
SQLAlchemy ORM models.

All models use String UUIDs as primary keys for portability. JSON columns use
SQLAlchemy's JSON type, which maps to TEXT in SQLite and JSONB in Postgres
(configure the Postgres dialect's json_serializer separately if needed).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class Project(Base):
    """
    Top-level container for a firm's automation request.

    Status lifecycle: 'active' -> 'building' -> 'ready' | 'error'
    """

    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now_utc
    )
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="active")

    conversations: Mapped[list[Conversation]] = relationship(
        "Conversation", back_populates="project", cascade="all, delete-orphan"
    )
    specs: Mapped[list[Spec]] = relationship(
        "Spec", back_populates="project", cascade="all, delete-orphan"
    )
    generated_agents: Mapped[list[GeneratedAgent]] = relationship(
        "GeneratedAgent", back_populates="project", cascade="all, delete-orphan"
    )
    run_history: Mapped[list[RunHistory]] = relationship(
        "RunHistory", back_populates="project", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Project id={self.id!r} name={self.name!r} status={self.status!r}>"


class Conversation(Base):
    """
    Discovery conversation turns for a project.

    `messages` is a JSON array of {role: str, content: str} dicts,
    matching the Anthropic Messages API message format.

    `discovery_state` is a JSON dict serialised from `DiscoveryState`. It is kept
    on the Conversation row (rather than a separate table) because state and messages
    are always read and written together. Nullable for backward compatibility with rows
    created before this column was added.
    """

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    messages: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    discovery_state: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True, default=None)

    project: Mapped[Project] = relationship("Project", back_populates="conversations")

    __table_args__ = (Index("ix_conversations_project_id", "project_id"),)

    def __repr__(self) -> str:
        return f"<Conversation id={self.id!r} project_id={self.project_id!r}>"


class Spec(Base):
    """
    A versioned AgentSpec document attached to a project.

    `spec_data` stores the full AgentSpec as a JSON dict. `version` is an
    incrementing integer so the latest spec can be retrieved with ORDER BY version DESC.
    The `schema_version` embedded in spec_data mirrors AgentSpec.schema_version for
    fast filtering without deserialisation.
    """

    __tablename__ = "specs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    spec_data: Mapped[dict] = mapped_column(JSON, nullable=False)
    version: Mapped[int] = mapped_column(nullable=False, default=1)

    project: Mapped[Project] = relationship("Project", back_populates="specs")
    generated_agents: Mapped[list[GeneratedAgent]] = relationship(
        "GeneratedAgent", back_populates="spec"
    )

    __table_args__ = (Index("ix_specs_project_id", "project_id"),)

    def __repr__(self) -> str:
        return f"<Spec id={self.id!r} project_id={self.project_id!r} version={self.version}>"


class GeneratedAgent(Base):
    """
    A built agent configuration derived from a Spec via a specific Template.

    `agent_config` stores the full AgentConfig as a JSON dict. One project may
    have multiple GeneratedAgent rows (one per build attempt or rebuild).
    """

    __tablename__ = "generated_agents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    spec_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("specs.id", ondelete="RESTRICT"), nullable=False
    )
    template_id: Mapped[str] = mapped_column(String(100), nullable=False)
    agent_config: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now_utc
    )

    project: Mapped[Project] = relationship("Project", back_populates="generated_agents")
    spec: Mapped[Spec] = relationship("Spec", back_populates="generated_agents")

    __table_args__ = (
        Index("ix_generated_agents_project_id", "project_id"),
        Index("ix_generated_agents_spec_id", "spec_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<GeneratedAgent id={self.id!r} project_id={self.project_id!r} "
            f"template_id={self.template_id!r}>"
        )


class RunHistory(Base):
    """
    A saved record of one agent run (one call to /run/stream).

    `results` stores the full list of FileResult dicts so past CSV downloads can
    be regenerated without re-running the agent.
    """

    __tablename__ = "run_history"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now_utc
    )
    file_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ok_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    review_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    results: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    project: Mapped[Project] = relationship("Project", back_populates="run_history")

    __table_args__ = (Index("ix_run_history_project_id", "project_id"),)

    def __repr__(self) -> str:
        return (
            f"<RunHistory id={self.id!r} project_id={self.project_id!r} "
            f"file_count={self.file_count}>"
        )
