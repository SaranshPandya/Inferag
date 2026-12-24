import asyncio
from typing import Optional
from uuid import UUID

import jwt
from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from inferag.settings import AUTH_DISABLED, SUPABASE_URL

bearer = HTTPBearer(auto_error=False)
issuer = f"{SUPABASE_URL.rstrip('/')}/auth/v1" if SUPABASE_URL else None
jwks_client = jwt.PyJWKClient(f"{issuer}/.well-known/jwks.json") if issuer else None


async def current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
    x_session_id: Optional[UUID] = Header(None),
) -> str:
    """Return the id that owns the caller's files.

    That is the Supabase user whose access token was sent or, with login off,
    the random id the visitor's browser made up. Knowing that id gives access to
    its files, so it must be unguessable; hence only UUIDs are accepted.
    """
    if AUTH_DISABLED:
        if x_session_id is None:
            raise HTTPException(status_code=400, detail="Send a random UUID as X-Session-Id")
        return f"session:{x_session_id}"
    if jwks_client is None:
        raise HTTPException(status_code=503, detail="Login is not configured: set SUPABASE_URL")
    if credentials is None:
        raise HTTPException(status_code=401, detail="Log in first")

    token = credentials.credentials
    try:
        # Downloads the public keys the first time, so keep it off the event loop.
        key = await asyncio.to_thread(jwks_client.get_signing_key_from_jwt, token)
        claims = jwt.decode(
            token, key, algorithms=["ES256", "RS256", "EdDSA"],
            audience="authenticated", issuer=issuer,
            options={"require": ["exp", "sub"]},
        )
    except jwt.PyJWKClientConnectionError:
        raise HTTPException(status_code=503, detail="Could not reach the login service")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired login")
    return claims["sub"]
