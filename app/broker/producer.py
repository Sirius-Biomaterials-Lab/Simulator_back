import json`r`nimport uuid`r`nfrom contextlib import suppress
from dataclasses import dataclass
from typing import Optional

import aio_pika
from aio_pika import DeliveryMode`r`nfrom aio_pika.exceptions import UnroutableError`r`nfrom aio_pika.abc import AbstractRobustConnection, AbstractChannel
from starlette_context import context
from starlette_context.errors import ContextDoesNotExistError
from starlette_context.header_keys import HeaderKeys

from app.logger import logger


@dataclass
class RabbitmqProducer:
    """
    Класс для отправки сообщений в RabbitMQ с долгоживущим соединением.
    """

    rabbit_url: str
    queue_name: str  # Название очереди, куда шлём
    queue_result: Optional[str]

    connection: Optional[AbstractRobustConnection] = None
    channel: Optional[AbstractChannel] = None

    # async def __aenter__(self):
    #     await self.open_connection()
    #     return self
    #
    # async def __aexit__(self, exc_type, exc_val, exc_tb):
    #     await self.close_connection()

    async def open_connection(self) -> None:
        """
        Устанавливаем соединение и открываем канал один раз.
        """
        # Если уже есть открытое соединение, ничего не делаем
        if self.connection and not self.connection.is_closed:
            return

        # 1) Соединяемся к RabbitMQ
        self.connection = await aio_pika.connect_robust(self.rabbit_url)
        # 2) Открываем канал внутри этого соединения
        self.channel = await self.connection.channel(publisher_confirms=True)
        # 3) Объявляем очередь (создаём, если её ещё нет)
        await self.channel.declare_queue(self.queue_name, durable=True)

    async def close_connection(self) -> None:
        """
        Закрываем канал и соединение при завершении приложения.
        """
        if self.channel and not self.channel.is_closed:
            await self.channel.close()
        if self.connection and not self.connection.is_closed:
            await self.connection.close()

    async def send_message(self, data: dict) -> str:
        """
        ���������� ������� � �������, ���������� ������� correlation_id � RPC-������� � �������.
        """
        if not self.queue_result:
            raise ValueError('Result queue name must be provided for RPC messaging')

        body = json.dumps(data).encode()
        await self.open_connection()
        try:
            try:
                correlation_id = context.get(HeaderKeys.correlation_id)
            except ContextDoesNotExistError:
                correlation_id = None

            if not correlation_id:
                correlation_id = str(uuid.uuid4())
                with suppress(ContextDoesNotExistError):
                    context[HeaderKeys.correlation_id] = correlation_id

            logger.info(
                'Publishing message to RabbitMQ queue=%s reply_to=%s correlation_id=%s',
                self.queue_name,
                self.queue_result,
                correlation_id,
            )

            message = aio_pika.Message(
                body=body,
                correlation_id=correlation_id,
                delivery_mode=DeliveryMode.PERSISTENT,
                reply_to=self.queue_result,
            )

            try:
                await self.channel.default_exchange.publish(
                    message,
                    routing_key=self.queue_name,
                    mandatory=True,
                )
            except UnroutableError as exc:
                logger.error('Failed to publish message to queue %s: %s', self.queue_name, exc)
                raise

            return correlation_id
        finally:
            await self.close_connection()

"""
async with RabbitmqService(
    rabbit_url="amqp://guest:guest@rabbitmq:5672/",
    queue_name="my_queue"
) as producer:
    await producer.send_message({"hello": "world"})
"""


