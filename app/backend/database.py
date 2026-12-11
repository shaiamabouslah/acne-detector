"""SQLite storage: one row per user, scan and chat message, so the app behaves
like a real multi-user product instead of a single-shot demo script."""
import datetime as dt
from pathlib import Path

from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, ForeignKey, JSON, text
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DB_PATH = Path(__file__).parent / "app.db"
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    display_name = Column(String, nullable=False)
    created_at = Column(DateTime, default=dt.datetime.utcnow)
    age = Column(Integer, nullable=True)
    weight_kg = Column(Float, nullable=True)
    skin_type = Column(String, nullable=True)  # "seche" | "grasse" | "mixte" | "normale" | "sensible"

    scans = relationship("Scan", back_populates="user")
    messages = relationship("ChatMessage", back_populates="user")
    conversations = relationship("Conversation", back_populates="user")
    notifications = relationship("Notification", back_populates="user")


class Scan(Base):
    __tablename__ = "scans"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime, default=dt.datetime.utcnow)
    image_path = Column(String, nullable=False)
    result = Column(JSON, nullable=False)  # the list analyze() returns

    user = relationship("User", back_populates="scans")


class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    title = Column(String, nullable=False, default="Nouvelle discussion")
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    user = relationship("User", back_populates="conversations")
    messages = relationship("ChatMessage", back_populates="conversation")


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=True)
    scan_id = Column(Integer, ForeignKey("scans.id"), nullable=True)
    created_at = Column(DateTime, default=dt.datetime.utcnow)
    role = Column(String, nullable=False)  # "user" | "assistant"
    content = Column(String, nullable=False)

    user = relationship("User", back_populates="messages")
    conversation = relationship("Conversation", back_populates="messages")


class Notification(Base):
    """Raised whenever a scan flags a concern that wasn't in the user's
    previous scan (or their first scan at all), so new issues get surfaced
    proactively instead of only showing up if the user opens the dashboard."""
    __tablename__ = "notifications"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    scan_id = Column(Integer, ForeignKey("scans.id"), nullable=True)
    concern_id = Column(String, nullable=False)
    severity = Column(Float, nullable=False)
    message = Column(String, nullable=False)
    created_at = Column(DateTime, default=dt.datetime.utcnow)
    read = Column(Boolean, default=False)

    user = relationship("User", back_populates="notifications")


def _ensure_column(table: str, column: str, decl: str):
    """Adds a column to an existing SQLite table if it isn't there yet, so
    upgrading the schema doesn't require wiping the local dev database."""
    with engine.connect() as conn:
        existing = {row[1] for row in conn.execute(text(f"PRAGMA table_info({table})"))}
        if column not in existing:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {decl}"))
            conn.commit()


def init_db():
    Base.metadata.create_all(engine)
    _ensure_column("users", "age", "INTEGER")
    _ensure_column("users", "weight_kg", "FLOAT")
    _ensure_column("users", "skin_type", "VARCHAR")
    _ensure_column("chat_messages", "conversation_id", "INTEGER")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
