from .accessor import get_broker_connection


# async def make_aqmp_consumer():
#     # # connection = await get_broker_connection()
#     # async with await get_broker_connection() as connection:
#     #     async with await connection.channel() as channel:
#     #         queue = await channel.declare_queue(
#     #             "callback_CANN_solver", durable=True
#     #         )

#     connection = await get_broker_connection()

#     # 2) Открываем канал
#     channel = await connection.channel()

#     # 3) Объявляем очередь
#     queue = await channel.declare_queue("result_CANN_solver", durable=True)
