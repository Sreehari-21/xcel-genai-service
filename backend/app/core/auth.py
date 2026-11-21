import secrets
from typing import Optional
from fastapi import Request, HTTPException, Security, status
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials
from app.core.config import settings
from app.core.logging import log_event

service_auth_header = APIKeyHeader(name="X-Service-Auth", auto_error=False)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_auth = HTTPBearer(auto_error=False)

async def verify_api_key(
    request: Request,
    service_auth_key: Optional[str] = Security(service_auth_header),
    header_key: Optional[str] = Security(api_key_header),
    bearer_creds: Optional[HTTPAuthorizationCredentials] = Security(bearer_auth)
) -> bool:
    """
    Validates service-to-service authentication for MAIRA backend integration.
    Supports:
      1. Primary MAIRA header: 'X-Service-Auth: <GENAI_SERVICE_KEY>'
      2. Backward-compatible header: 'X-API-Key: <key>'
      3. Standard bearer token: 'Authorization: Bearer <key>'
    If GENAI_SERVICE_KEY or SERVICE_API_KEY is configured:
      Validates key via constant-time comparison (secrets.compare_digest).
    If no key is configured in settings:
      Allows transparent unauthenticated access (local development mode).
    """
    configured_key = settings.genai_service_key or settings.service_api_key
    if not configured_key or not configured_key.strip():
        # Prevent silent public exposure: in production or when dev access is disallowed, require configured key
        if settings.environment.lower() == "production" or not settings.allow_insecure_dev_access:
            log_event(
                "ERROR",
                "Service configuration error: GENAI_SERVICE_KEY is required in production environment."
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Security Configuration Error: GENAI_SERVICE_KEY must be configured in production environment."
            )
        # Open access permitted only in explicit local development mode
        return True

    provided_key = None
    if service_auth_key:
        provided_key = service_auth_key.strip()
    elif header_key:
        provided_key = header_key.strip()
    elif bearer_creds and bearer_creds.credentials:
        provided_key = bearer_creds.credentials.strip()

    if not provided_key or not secrets.compare_digest(provided_key, configured_key.strip()):
        client_host = request.client.host if request.client else "unknown"
        log_event(
            "ERROR",
            f"Unauthorized service request to {request.method} {request.url.path} from client {client_host}"
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid or missing service authentication key. Provide via 'X-Service-Auth' header."
        )

    return True

