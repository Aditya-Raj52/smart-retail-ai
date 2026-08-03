"""
Simple API-key header auth to simulate production security, per project spec
(C4: "Add basic auth or API key header for the endpoints").

For a real deployment, replace this with OAuth2 / JWT and store keys hashed
in a database rather than an environment variable.
"""
import os

from fastapi import Header, HTTPException, status

API_KEY = os.environ.get("API_KEY", "demo-key-123")


def require_api_key(x_api_key: str = Header(..., description="API key for authentication")) -> str:
    if x_api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Set header 'X-API-Key'.",
        )
    return x_api_key
