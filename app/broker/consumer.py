import asyncio
import contextlib
import json
import logging
import pickle
from dataclasses import dataclass, field
from typing import Optional, Callable, Any, Dict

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
    try:

        return pickle.loads(body)
    except Exception as e:
        logging.info("Error pickle.loads%s", e)
        pass
    try:
        return json.loads(body)
    except Exception as e:
        logging.info("Error json.loads%s", e)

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
    deserializer: Deserializer = _auto_deserialize

    connection: Optional[AbstractRobustConnection] = None
    channel: Optional[AbstractChannel] = None
    queue: Optional[AbstractQueue] = None
    _consumer_tag: Optional[str] = None

    # --- Новое: реестр ожиданий и буфер «пришло раньше, чем подождали»
    _waiters: Dict[str, asyncio.Future] = field(
        default_factory=dict, init=False
    )
    _buffer: Dict[str, Any] = field(default_factory=dict, init=False)
    _handler: Optional[Handler] = None

    async def open_connection(self) -> None:
        if self.connection and not self.connection.is_closed:
            return
        self.connection = await aio_pika.connect_robust(self.rabbit_url)
        self.channel = await self.connection.channel()
        await self.channel.set_qos(prefetch_count=self.prefetch_count)

        self.queue = await self.channel.declare_queue(
            self.queue_name, durable=True
        )
        self._consumer_tag = await self.queue.consume(self._on_message)

    async def close_connection(self) -> None:
        if self.queue and self._consumer_tag:
            with contextlib.suppress(Exception):
                await self.queue.cancel(self._consumer_tag)
        if self.channel and not self.channel.is_closed:
            await self.channel.close()
        if self.connection and not self.connection.is_closed:
            await self.connection.close()
        # отменим всех ждущих, чтобы не зависали
        for fut in self._waiters.values():
            if not fut.done():
                fut.cancel()
        self._waiters.clear()

    async def subscribe(self, handler: Handler) -> None:
        # Опциональный общий обработчик (стрим логов/прогресс и т.п.)
        self._handler = handler

    async def wait_for(
        self, correlation_id: str, timeout: Optional[float] = None
    ) -> Any:
        """Дождаться сообщения с нужным correlation_id."""

        if correlation_id in self._buffer:
            return self._buffer.pop(correlation_id)

        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._waiters[correlation_id] = fut
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._waiters.pop(correlation_id, None)

    async def _on_message(self, message: AbstractIncomingMessage) -> None:
        # При ошибке — вернём в очередь (requeue=True)
        async with message.process(requeue=True):
            cid = message.correlation_id or ""
            payload = self.deserializer(message.body)

            logging.info(
                "consumer %s: cid=%s",
                self.queue_name,
                cid,
            )
            logging.info(f"{self._waiters}")
            # Если кого-то ждут по этому cid — разбудим
            fut = self._waiters.get(cid)
            if fut and not fut.done():
                fut.set_result(payload)
                return

            # Иначе, если есть общий обработчик — отдадим ему
            if self._handler is not None:
                try:
                    maybe_coro = self._handler(payload, message)
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
                    return
                except Exception as e:
                    logging.exception("consumer handler failed: %s", e)
                    raise  # message.process(requeue=True) перекинет в очередь
            logging.info("set in buffer%s", self._buffer)
            # Никто не ждёт — складируем в буфер (пригодится, когда вызовут wait_for)
            self._buffer[cid] = payload
            logging.info("buffer%s", self._buffer)
