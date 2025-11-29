from dataclasses import dataclass

from redis.asyncio import Redis

from app.modules.cache import ModuleCache
from app.settings import settings


@dataclass
class CANNCache(ModuleCache):
    """Cache layer for anisotropic module data using Redis"""

    redis: Redis
    TTL_SECONDS = settings.ISOTROPIC_TTL_SECONDS  # Reuse same TTL setting

    def _key_prefix(self, session_id: str) -> str:
        return f"storage:{session_id}:cann"

    async def set_energy_file(self, session_id: str, energy_text: str):
        key = f"{self._key_prefix(session_id)}:energy"
        async with self.redis as redis:
            await redis.hset(key, "CANN_Energy", value=energy_text.encode())
            await self.redis.expire(key, self.TTL_SECONDS)

    async def get_energy_file(self, session_id: str) -> str:
        key = f"{self._key_prefix(session_id)}:energy"
        async with self.redis as redis:
            return (await redis.hget(key, "CANN_Energy")).decode()
