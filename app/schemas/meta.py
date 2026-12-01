from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class MetaConnectUrlResponse(BaseModel):
    authorization_url: str
    state_expires_at: datetime


class MetaAccountRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ig_user_id: str
    username: str | None
    account_type: str | None
    token_expires_at: datetime | None
    scopes: list[str]
    connected_at: datetime
    updated_at: datetime


class MetaCallbackResponse(BaseModel):
    connected: bool
    account: MetaAccountRead
