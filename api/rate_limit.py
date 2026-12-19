"""Server-side tenants and atomic Redis quotas."""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Annotated, Self

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.exceptions import RedisError

from api.middleware import APIError
from serving.tensor import Identifier

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Limit = Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)]


class Tenant(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Identifier
    key_sha256: Digest = Field(repr=False)
    models: frozenset[Identifier] = Field(min_length=1)
    requests_per_minute: Limit
    rows_per_day: Limit


class AccessPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    admin_sha256: Digest | None = Field(default=None, repr=False)
    tenants: tuple[Tenant, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_identities(self) -> Self:
        names = {tenant.name for tenant in self.tenants}
        keys = {tenant.key_sha256 for tenant in self.tenants}
        if len(names) != len(self.tenants) or len(keys) != len(self.tenants):
            raise ValueError("Each tenant must have a unique name and API key")
        if self.admin_sha256 in keys:
            raise ValueError("An administrator key cannot also be a tenant key")
        return self

    @classmethod
    def load(cls, path: Path) -> "AccessPolicy":
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8-sig"))
        except (ValueError, OSError):
            # A validation error can include an accidentally pasted plaintext credential.
            raise ValueError("Cannot read or validate GATEWAY_ACCESS_FILE") from None


# Redis executes both checks and both charges without interleaving another request.
# Each fixed window starts on its first accepted request. Rejections change neither key.
_CHARGE = """
local requests = tonumber(redis.call('GET', KEYS[1]) or '0')
local rows = tonumber(redis.call('GET', KEYS[2]) or '0')
local count = tonumber(ARGV[3])
if rows + count > tonumber(ARGV[2]) then
    return {2, redis.call('PTTL', KEYS[2])}
end
if requests >= tonumber(ARGV[1]) then
    return {1, redis.call('PTTL', KEYS[1])}
end
if redis.call('INCR', KEYS[1]) == 1 then redis.call('EXPIRE', KEYS[1], 60) end
if redis.call('INCRBY', KEYS[2], count) == count then redis.call('EXPIRE', KEYS[2], 86400) end
return {0, 0}
"""


async def admit(request: Request, count: int) -> None:
    tenant = request.state.tenant
    if tenant is None:
        return
    if count > tenant.rows_per_day:
        raise APIError(429, "quota_exceeded", "Batch exceeds the daily row quota")
    state = request.app.state
    scope = json.dumps([state.settings.limit_namespace, tenant.name]).encode()
    prefix = "ig:limits:{" + hashlib.sha256(scope).hexdigest() + "}:"
    try:
        if state.redis is None:
            raise RedisError
        async with asyncio.timeout(0.5):
            reason, ms = await state.redis.eval(
                _CHARGE,
                2,
                prefix + "requests",
                prefix + "rows",
                tenant.requests_per_minute,
                tenant.rows_per_day,
                count,
            )
    except (RedisError, TimeoutError, OSError) as exc:
        raise APIError(503, "limits_unavailable", "Cannot verify usage limits") from exc
    if reason:
        code = "rate_limited" if reason == 1 else "quota_exceeded"
        retry = str(max(1, (ms + 999) // 1000))
        raise APIError(429, code, "Tenant limit reached", {"Retry-After": retry})
