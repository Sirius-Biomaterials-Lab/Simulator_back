from typing import Annotated

from fastapi import Depends

from app.settings import settings
from .consumer import RabbitmqConsumer
from .producer import RabbitmqProducer

producer = RabbitmqProducer(
    rabbit_url=settings.rabbit_url,
    # queue_name=settings.RABBIT_QUEUE_CANN,
    # queue_result=settings.RABBIT_QUEUE_RESULT_CANN,
    queue_name=settings.RABBIT_QUEUE_DIC,
    queue_result=settings.RABBIT_QUEUE_RESULT_DIC,
)


async def get_broker_producer() -> RabbitmqProducer:
    return RabbitmqProducer(
        rabbit_url=settings.rabbit_url,
        # queue_name=settings.RABBIT_QUEUE_CANN,
        queue_name=settings.RABBIT_QUEUE_DIC,
        queue_result=settings.RABBIT_QUEUE_RESULT_DIC,
        # queue_result=settings.RABBIT_QUEUE_RESULT_CANN,
    )


async def start_producer():
    await producer.open_connection()


async def shutdown_producer():
    await producer.close_connection()


ProducerDep = Annotated[RabbitmqProducer, Depends(lambda: producer)]


consumer = RabbitmqConsumer(
    rabbit_url=settings.rabbit_url, queue_name=settings.RABBIT_QUEUE_RESULT_CANN
)


async def get_broker_consumer() -> RabbitmqConsumer:
    return RabbitmqConsumer(
        rabbit_url=settings.rabbit_url,
        queue_name=settings.RABBIT_QUEUE_RESULT_CANN,
    )


async def start_consumer():
    await consumer.open_connection()


async def shutdown_consumer():
    await consumer.close_connection()


ConsumerDep = Annotated[RabbitmqConsumer, Depends(lambda: consumer)]
