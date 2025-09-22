import json
import logging
import pickle
from dataclasses import dataclass
from typing import Optional, Callable, Any

import aio_pika
from aio_pika.abc import (
    AbstractRobustConnection,
    AbstractChannel,
    AbstractQueue,
    AbstractIncomingMessage,
)

Deserializer = Callable[[bytes], Any]
Handler = Callable[[Any, AbstractIncomingMessage], "asyncio.Future | Any"]


def _auto_deserialize(body: bytes) -> Any:
    # Сначала попробуем pickle (ваш CANN сервис шлёт pickle.dumps)
    try:
        return pickle.loads(body)
    except Exception as e:
        pass
    # Потом JSON
    try:
        return json.loads(body)
    except Exception as e:
        pass
    # Иначе — сырые bytes
    return body


@dataclass
class RabbitmqConsumer:
    """
    Консюмер для чтения ответов из result_{queue_name}.

    Использование:
        consumer = RabbitmqConsumer("amqp://guest:guest@rabbitmq:5672/", "CANN_solver")
        await consumer.open_connection()
        await consumer.subscribe(print_handler)          # вариант 1: общий колбэк
        result = await consumer.wait_for(corr_id, 60)   # вариант 2: ждать конкретный correlation_id
    """

    rabbit_url: str
    # queue_name: str
    queue_name: Optional[str] = None
    prefetch_count: int = 10

    connection: Optional[AbstractRobustConnection] = None
    channel: Optional[AbstractChannel] = None
    queue: Optional[AbstractQueue] = None
    _consumer_tag: Optional[str] = None

    async def open_connection(self) -> None:
        if self.connection and not self.connection.is_closed:
            return
        self.connection = await aio_pika.connect_robust(self.rabbit_url)
        self.channel = await self.connection.channel()
        await self.channel.set_qos(prefetch_count=self.prefetch_count)

        # durable=True — чтобы очередь была видна и не исчезала после рестарта брокера
        self.queue = await self.channel.declare_queue(
            self.queue_name, durable=True
        )
        # Включаем потребление сразу — один общий обработчик,
        # который раздаёт сообщения по futures/handlers.
        self._consumer_tag = await self.queue.consume(self._on_message)

    async def close_connection(self) -> None:
        if self.queue and self._consumer_tag:
            try:
                await self.queue.cancel(self._consumer_tag)
            except Exception as e:
                pass
        if self.channel and not self.channel.is_closed:
            await self.channel.close()
        if self.connection and not self.connection.is_closed:
            await self.connection.close()

    async def _on_message(self, message: AbstractIncomingMessage) -> None:
        async with message.process():
            try:
                payload = _auto_deserialize(message.body)
                logging.info(f"correlation_id: {message.correlation_id}")
                logging.info(f"Consumer: payload from {self.queue_name}: {payload}")
            except Exception as e:
                # Исключение внутри handler не должно уронить consumer;
                # можно добавить логирование по вкусу.
                logging.error(f"{e}")
                raise Exception(f"{e=}")


# --- Пример использования ---
# async def main():
#     consumer = RabbitmqConsumer("amqp://guest:guest@rabbitmq:5672/", "CANN_solver")
#     await consumer.open_connection()
#
#     async def on_any_reply(payload, msg):
#         print("Reply:", payload, "cid:", msg.correlation_id)
#
#     await consumer.subscribe(on_any_reply)
#
#     # Если хотим дождаться конкретного ответа:
#     # result = await consumer.wait_for(corr_id="some-uuid", timeout=3600)
#     # print("RPC result:", result)
#
#     # держим процесс
#     # await asyncio.Future()
#
# # asyncio.run(main())


# async def make_aqmp_consumer():
#     # # connection = await get_broker_connection()
#     # async with await get_broker_connection() as connection:
#     #     async with await connection.channel() as channel:
#     #         queue = await channel.declare_queue(
#     #             "callback_CANN_solver", durable=True
#     #         )
#
#     connection = await get_broker_connection()
#
#     # 2) Открываем канал
#     channel = await connection.channel()
#
#     # 3) Объявляем очередь
#     queue = await channel.declare_queue("result_CANN_solver", durable=True)
