import logging.config
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette_context import plugins
from starlette_context.middleware import RawContextMiddleware

from app.auth import router as auth_router
from app.broker.producer import RabbitmqProducer

# from app.broker import producer
from app.logger import LOGGING_CONFIG, logger
from app.modules import routers as models_router
from app.settings import settings
from monitoring.collection_metrics import collection_metrics
from monitoring.sentry import start_sentry

routers = [auth_router, *models_router]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # await make_aqmp_consumer()
    producer = RabbitmqProducer(
        rabbit_url=settings.rabbit_url, queue_name=settings.RABBIT_QUEUE_CANN
    )
    await producer.open_connection()
    app.state.rabbit_producer = producer

    yield

    await producer.close_connection()


def create_app() -> FastAPI:
    logging.config.dictConfig(LOGGING_CONFIG)
    logger.info("Start App")
    app = FastAPI(docs_url="/swagger")
    start_sentry()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "https://localhost:5173",
            "http://localhost:5173",
            "https://localhost:5174",
            "http://localhost:5174",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(
        RawContextMiddleware, plugins=[plugins.CorrelationIdPlugin()]
    )

    for router in routers:
        app.include_router(router)

    collection_metrics(app)

    #
    @app.get("/rabbit_test")
    async def get_rabbit_test(request: Request):
        producer = app.state.rabbit_producer
        await producer.send_message({"test": 123})

    return app


if __name__ == "__main__":
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
    # uvicorn.run('app.main:create_app', factory=True, host='127.0.0.1', port=8000, workers=2)
    # uvicorn.run('app.main:app', host='0.0.0.0', port=8000)
