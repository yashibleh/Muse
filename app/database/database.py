"""SQLAlchemy engine/session. SQLite for local dev, PostgreSQL for production (same models)."""
from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

_kwargs = {"connect_args": {"check_same_thread": False}} if settings.database_url.startswith("sqlite") else {"pool_pre_ping": True}
engine = create_engine(settings.database_url, **_kwargs)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    from app.database import models  # noqa: F401  (register tables)
    Base.metadata.create_all(engine)


def get_session():
    with SessionLocal() as session:
        yield session
