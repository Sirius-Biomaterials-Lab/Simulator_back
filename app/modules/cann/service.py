from contextlib import suppress
from dataclasses import dataclass
from textwrap import dedent
from typing import Optional

from fastapi import UploadFile
from starlette_context import context
from starlette_context.errors import ContextDoesNotExistError
from starlette_context.header_keys import HeaderKeys

from app.broker.management import ProducerDep, ConsumerDep
from app.exception import DataNotFound
from app.logger import logger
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

        logger.info('Received correlation %s', correlation_id)
        result = await self.consumer.wait_for(
            correlation_id=correlation_id, timeout=3600
        )
        logger.info("RPC result:", result)
        # await self.producer.close_connection()

    async def get_result(self, session_id):
        with suppress(ContextDoesNotExistError):
            correlation_id = context.get(HeaderKeys.correlation_id)
        logger.info(f"Received correlation %s", correlation_id)
        result = await self.consumer.wait_for(
            correlation_id=correlation_id, timeout=3600
        )

        logger.info("RPC result:", result)
        pass

    async def calculate_energy(self, session_id: str) -> str:
        # Если параметры должны быть из хранилища — раскомментируйте и используйте

        energy = dedent(
            """\
        # Auto-generated .energy for CANN_Model_all (CANN)
        # Model type: ModelArchitecture_I5
        # Total terms: 24
    
        Var c1 = 0.00043784586, k1 = 0.00068104046
            c2 = 0.00046590334, k2 = 0.24817671
            c3 = 0, k3 = 0
            c4 = 4.7819601e-05, k4 = 0.088022575
            c5 = 0.00057991344, k5 = 0.84342748
            c6 = 0.19919404, k6 = 0.00055107416
            c7 = 0.00020231984, k7 = 0.00083589391
            c8 = 0.37949374, k8 = 0.0010451034
            c9 = 0, k9 = 0
            c10 = 0.38069332, k10 = 1.0128018
            c11 = 0.94410074, k11 = 0.37088367
            c12 = 0.37519887, k12 = 1.0320764
            c13 = 0.00057638368, k13 = 0.23509137
            c14 = 0, k14 = 0
            c15 = 0.0032792874, k15 = 0.21102384
            c16 = 0.43333731, k16 = 1.0179563
            c17 = 0.33745337, k17 = 0.4257693
            c18 = 0.40537581, k18 = 0.58712292
            c19 = 0.0015900801, k19 = 0.16764824
            c20 = 0.0040256605, k20 = 0.54045027
            c21 = 0.0090384409, k21 = 0.14401403
            c22 = 0.10893566, k22 = 0.15263145
            c23 = 0.083326958, k23 = 0.69338465
            c24 = 0.0965866, k24 = 0.40010658;  # [MPa]
    
        # Инварианты для анизотропной модели
        Fiber f, s;
        Let I3d_1 = I[1] + 1/I[2];
        Let I3d_2 = I[2] + I[1]/I[2];
        Let I4 = I[f];
        Let I5 = I[f,s];
    
        Potential = c1 * (I3d_1 - 3) +
                   c2 * (exp(k2 * (I3d_1 - 3)) - 1) +
                   c4 * (I3d_1 - 3)^2 +
                   c5 * (exp(k5 * (I3d_1 - 3)^2) - 1) +
                   c6 * ln(1 - k6 * (I3d_1 - 3)^2) +
                   c7 * (I3d_2 - 3) +
                   c8 * (exp(k8 * (I3d_2 - 3)) - 1) +
                   c10 * (I3d_2 - 3)^2 +
                   c11 * (exp(k11 * (I3d_2 - 3)^2) - 1) +
                   c12 * ln(1 - k12 * (I3d_2 - 3)^2) +
                   c13 * (I4 - 1) +
                   c15 * ln(1 - k15 * (I4 - 1)) +
                   c16 * (I4 - 1)^2 +
                   c17 * (exp(k17 * (I4 - 1)^2) - 1) +
                   c18 * ln(1 - k18 * (I4 - 1)^2) +
                   c19 * (I5 - 1) +
                   c20 * (exp(k20 * (I5 - 1)) - 1) +
                   c21 * ln(1 - k21 * (I5 - 1)) +
                   c22 * (I5 - 1)^2 +
                   c23 * (exp(k23 * (I5 - 1)^2) - 1) +
                   c24 * ln(1 - k24 * (I5 - 1)^2);
        """
        )
        return energy

    async def predict(self, session_id: str, file: UploadFile):
        pass

    @staticmethod
    def _validate_and_process_file(filename: str, content: bytes) -> bytes:
        return content

