from fastapi import Depends

from app.broker.management import ProducerDep, ConsumerDep
from app.modules.dic.dic_cache import DICCache
from app.modules.dic.service import DICService
from app.modules.dic.solver import DICSolver
from app.storage.redis.accessor import get_redis_connection


async def get_dic_cache_repository(
    redis_connection=Depends(get_redis_connection),
) -> DICCache:
    """Get anisotropic cache repository instance"""
    return DICCache(redis_connection)


async def get_dic_service(
    producer: ProducerDep,
    consumer: ConsumerDep,
    cann_cache=Depends(get_dic_cache_repository),
) -> DICService:
    """Get anisotropic service instance"""
    return DICService(
        module_cache=cann_cache,
        solver=DICSolver(),
        producer=producer,
        consumer=consumer,
    )
