from dataclasses import dataclass
from itertools import chain
from typing import Optional

from fastapi import UploadFile

from app.broker.management import ProducerDep, ConsumerDep
from app.exception import DataNotFound
from app.logger import logger
from app.modules.cann.shema import (
    CANNMetric,
    CANNGetResultResponse,
    CANNParameterValue,
)
from app.modules.service import ModuleService


@dataclass
class CANNService(ModuleService):
    """Service layer for anisotropic module using SOLID principles"""

    producer: ProducerDep
    consumer: ConsumerDep

    async def set_model_config(
        self,
        session_id: str,
        model_type: str,
        polynomial_degree: int,
        activation_functions: list[str],
        init_alpha: Optional[float] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        """Store model configuration"""
        params = {
            "model_type": model_type,
            "activation_functions": activation_functions,
            "polynomial_degree": polynomial_degree,
            "init_alpha": init_alpha,
            "epochs": epochs,
            "batch_size": batch_size,
        }
        await self.module_cache.set_model_params(session_id, params)

    async def fit(self, session_id: str):
        params = await self.module_cache.get_model_params(session_id)
        filename_to_bytes = await self.module_cache.get_files_data(session_id)

        if not filename_to_bytes:
            raise DataNotFound("No data files found. Please upload data first.")
        files_meta = []

        for filename, bytes_data in filename_to_bytes.items():
            files_meta.append(
                {
                    "filename": filename.decode("utf-8"),
                    "content_b64": bytes_data.decode("utf-8"),
                }
            )

        payload = {
            "session_id": session_id,
            "model_type": params["model_type"],
            "polynomial_degree": params["polynomial_degree"],
            "activation_functions": params["activation_functions"],
            "init_alpha": params["init_alpha"],
            "epochs": params["epochs"],
            "batch_size": params["batch_size"],
            "files": files_meta,
        }
        # await self.producer.open_connection()
        correlation_id = await self.producer.send_message(payload)

        logger.info("Received correlation %s", correlation_id)
        return correlation_id
        # logger.info("RPC result:", result)
        # await self.producer.close_connection()

    async def get_result(
        self, session_id: str, correlation_id: str, timeout: float = 120.0
    ) -> CANNGetResultResponse:

        logger.info(f"Get_result: Received correlation %s", correlation_id)

        result = await self.consumer.wait_for(correlation_id, timeout=timeout)
        metrics = []
        for metric in result["metrics"]:
            category = metric.pop("Category")
            for key, value in metric.items():
                metrics.append(
                    {"name": f"{category}_{key}", "value": float(value)}
                )

        parameters = [
            {"name": key, "value": value}
            for key, value in chain.from_iterable(
                param.items() for param in result["parameters"]
            )
        ]
        optimization_params = {
            "parameters": {
                key: value
                for param in parameters
                for key, value in param.items()
            },
            "metrics": {
                key: value
                for metric in metrics
                for key, value in metric.items()
            },
        }

        await self.module_cache.set_optimization_params(
            session_id, optimization_params
        )

        await self.module_cache.set_energy_file(
            session_id, result["energy_file_text"]
        )
        logger.info("fit result: session=%s", session_id)

        return CANNGetResultResponse(
            status="ok",
            parameters=[
                CANNParameterValue(**parameter) for parameter in parameters
            ],
            metrics=[CANNMetric(**metric) for metric in metrics],
            plot_data=result["plot"],
        )

    async def calculate_energy(self, session_id: str) -> str:
        return await self.module_cache.get_energy_file(session_id)

    async def predict(self, session_id: str, file: UploadFile):
        pass

    @staticmethod
    def _validate_and_process_file(filename: str, content: bytes) -> bytes:
        return content
