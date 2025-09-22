from fastapi import Depends

from app.broker.management import ProducerDep, ConsumerDep
from app.modules.cann.cann_cache import CANNCache
from app.modules.cann.service import CANNService
from app.modules.cann.solver import CANNSolver
from app.storage.redis.accessor import get_redis_connection


async def get_cann_cache_repository(
    redis_connection=Depends(get_redis_connection),
) -> CANNCache:
    """Get anisotropic cache repository instance"""
    return CANNCache(redis_connection)


async def get_cann_service(
    producer: ProducerDep,
    consumer: ConsumerDep,
    cann_cache=Depends(get_cann_cache_repository),
) -> CANNService:
    """Get anisotropic service instance"""
    return CANNService(
        module_cache=cann_cache,
        solver=CANNSolver(),
        producer=producer,
        consumer=consumer,
    )
