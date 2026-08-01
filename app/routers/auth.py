import hmac

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.auth import create_token
from app.config import settings

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    token: str
    username: str


@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest):
    ok = hmac.compare_digest(payload.username, settings.admin_username) and hmac.compare_digest(
        payload.password, settings.admin_password
    )
    if not ok:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return LoginResponse(token=create_token(payload.username), username=payload.username)
