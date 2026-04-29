from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class StoredFinding(BaseModel):
    id: UUID
    session_id: UUID
    content: str
    source_url: str | None = None
    similarity: float | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SessionRecord(BaseModel):
    id: UUID
    user_id: str
    query: str
    status: str
    created_at: datetime
    completed_at: datetime | None = None
