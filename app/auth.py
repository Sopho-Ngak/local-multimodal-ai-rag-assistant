import logging
import secrets
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from psycopg.errors import UndefinedTable
from starlette.concurrency import run_in_threadpool

from app import db
from app.config import settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
SESSION_MAX_AGE = 8 * 60 * 60


def valid_admin_credentials(username: str, password: str) -> bool:
    is_user_ok = secrets.compare_digest(username.encode(), settings.admin_username.encode())
    is_pass_ok = secrets.compare_digest(password.encode(), settings.admin_password.encode())
    return is_user_ok and is_pass_ok


def create_admin_session() -> str:
    session_id = secrets.token_urlsafe(32)
    with db.pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('admin_sessions')")
            if cur.fetchone()[0] is None:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS admin_sessions (
                        session_id TEXT PRIMARY KEY,
                        expires_at TIMESTAMPTZ NOT NULL
                    )
                    """
                )
            cur.execute("DELETE FROM admin_sessions WHERE expires_at <= NOW()")
            cur.execute(
                "INSERT INTO admin_sessions (session_id, expires_at) VALUES (%s, NOW() + (%s * INTERVAL '1 second'))",
                (session_id, SESSION_MAX_AGE),
            )
    return session_id


def has_admin_session(request: Request) -> bool:
    session_id = request.session.get("session_id")
    if request.session.get("admin") != settings.admin_username or not isinstance(session_id, str):
        return False
    try:
        with db.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM admin_sessions WHERE session_id = %s AND expires_at > NOW()",
                    (session_id,),
                )
                return cur.fetchone() is not None
    except UndefinedTable:
        logging.getLogger(__name__).warning("Admin sessions table is missing; sign in to recreate it.")
        return False


def revoke_admin_session(session_id: str) -> None:
    with db.pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM admin_sessions WHERE session_id = %s", (session_id,))


async def verify_admin(request: Request) -> str:
    """Protects the internal Admin Portal and ingestion routes."""
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin:
            parsed = urlsplit(origin)
            if (parsed.scheme, parsed.netloc) != (request.url.scheme, request.url.netloc):
                raise HTTPException(status_code=403, detail="Invalid request origin")

    if await run_in_threadpool(has_admin_session, request):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            token = request.headers.get("X-CSRF-Token")
            if not token and request.url.path == "/logout":
                token = (await request.form()).get("csrf_token")
            expected = request.session.get("csrf_token", "")
            if not isinstance(token, str) or not expected or not secrets.compare_digest(token.encode(), expected.encode()):
                raise HTTPException(status_code=403, detail="Invalid CSRF token")
        return request.session["admin"]

    if request.headers.get("HX-Request"):
        raise HTTPException(status_code=401, detail="Sign in required", headers={"HX-Redirect": "/login"})
    raise HTTPException(status_code=303, headers={"Location": "/login"})


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Protects public /chat and /search endpoints used by external frontend apps."""
    if not api_key or not secrets.compare_digest(api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-API-Key header",
        )
    return api_key