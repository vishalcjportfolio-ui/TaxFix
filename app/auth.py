"""Lightweight HMAC-signed bearer-token auth.

Not a full IAM system — good enough to gate the admin panel behind a login.
For production, swap for OAuth/JWT with proper user storage. Credentials come
from config (`ADMIN_USERNAME` / `ADMIN_PASSWORD`).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import time

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

_bearer = HTTPBearer(auto_error=False)


def _sign(payload: str) -> str:
    sig = hmac.new(settings.secret_key.encode(), payload.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(sig).decode().rstrip("=")


def create_token(username: str) -> str:
    exp = int(time.time()) + settings.token_ttl_hours * 3600
    payload = f"{username}:{exp}"
    body = base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
    return f"{body}.{_sign(payload)}"


def verify_token(token: str) -> str | None:
    try:
        body, sig = token.split(".", 1)
        payload = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)).decode()
        username, exp = payload.rsplit(":", 1)
    except Exception:
        return None
    if not hmac.compare_digest(sig, _sign(payload)):
        return None
    if int(exp) < time.time():
        return None
    return username


def get_current_user(creds: HTTPAuthorizationCredentials = Depends(_bearer)) -> str:
    if creds is None or (user := verify_token(creds.credentials)) is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
