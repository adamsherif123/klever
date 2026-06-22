"""
Database engine and session factory.

SQLite is used by default. To switch to Postgres, set the DATABASE_URL environment
variable to a valid Postgres DSN (e.g. postgresql+psycopg2://user:pass@host/db).
The ORM layer is database-agnostic; no raw SQL is used anywhere in this project.
"""

from __future__ import annotations

import os
from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from storage.models import Base

_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./klever.db")

# connect_args is SQLite-specific; Postgres does not need it.
_connect_args = {"check_same_thread": False} if _DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    _DATABASE_URL,
    connect_args=_connect_args,
    echo=os.getenv("SQL_ECHO", "false").lower() == "true",
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def create_tables() -> None:
    """
    Create all tables and apply lightweight SQLite column migrations.

    `create_all` handles new tables but silently skips columns added to existing
    tables. The ALTER TABLE block below handles those additions for SQLite dev
    databases. When migrating to Postgres, replace this with Alembic.
    """
    Base.metadata.create_all(bind=engine)
    if _DATABASE_URL.startswith("sqlite"):
        _sqlite_add_missing_columns()


def _sqlite_add_missing_columns() -> None:
    """Add columns introduced after the initial schema was created."""
    _migrations = [
        "ALTER TABLE conversations ADD COLUMN discovery_state TEXT",
    ]
    with engine.connect() as conn:
        for stmt in _migrations:
            try:
                conn.execute(text(stmt))
                conn.commit()
            except Exception:
                # Column already exists — safe to ignore.
                pass


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session and closes it when done."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
