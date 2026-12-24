import asyncio
from typing import Optional

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from inferag.settings import AUTH_DISABLED, SUPABASE_URL

bearer = HTTPBearer(auto_error=False)
issuer = f"{SUPABASE_URL.rstrip('/')}/auth/v1" if SUPABASE_URL else None
jwks_client = jwt.PyJWKClient(f"{issuer}/.well-known/jwks.json") if issuer else None


async def current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> str:
    """Return the id of the Supabase user whose access token was sent."""
    if AUTH_DISABLED:
        return "local"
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
