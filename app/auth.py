import secrets
from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader, HTTPBasic, HTTPBasicCredentials
from app.config import settings

basic_security = HTTPBasic()
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_admin(credentials: HTTPBasicCredentials = Depends(basic_security)) -> str:
    """Protects the internal Admin Portal and ingestion routes."""
    is_user_ok = secrets.compare_digest(credentials.username, settings.admin_username)
    is_pass_ok = secrets.compare_digest(credentials.password, settings.admin_password)
    if not (is_user_ok and is_pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Protects public /chat and /search endpoints used by external frontend apps."""
    if not api_key or not secrets.compare_digest(api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-API-Key header",
        )
    return api_key