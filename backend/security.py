"""API key check for the endpoints other teams consume.

Adapted from the "API y agente básico" masterclass (AI Engineering).
If API_KEY is empty in the .env, the check is skipped (local demo).
"""

import logging
import secrets

from config import config
from fastapi import Header, HTTPException

logger = logging.getLogger("api")


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if not config.API_KEY:
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key, config.API_KEY):
        logger.warning("Request rejected: missing or invalid X-API-Key")
        raise HTTPException(status_code=401, detail="API key inválida o ausente")
