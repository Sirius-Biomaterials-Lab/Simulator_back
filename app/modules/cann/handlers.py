from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
    Cookie,
)
from starlette.responses import PlainTextResponse

from app.auth.handlers import get_session_data
from app.exception import DataNotFound, DataNotCorrect
from app.logger import logger
from app.modules.cann.cann_dependency import (
    get_cann_service,
)
from app.modules.cann.service import CANNService
from app.modules.cann.shema import (
    CANNUploadRequest,
    CANNResponse,
    CANNFitResponse,
)
from app.settings import settings

router = APIRouter(
    prefix="/modules/cann",
    tags=["CANN"],
    dependencies=[Depends(get_session_data)],
)


ServiceDep = Annotated[CANNService, Depends(get_cann_service)]


@router.post(
    "/upload_model",
    response_model=CANNResponse,
    responses={
        200: {"model": CANNResponse, "description": "Upload successful"},
        400: {
            "model": CANNResponse,
            "description": "Invalid file or parameters",
        },
    },
    description="Uploads model files (.csv) for CANN processing.",
)
async def upload_model(
    service: ServiceDep,
    body: CANNUploadRequest = Depends(CANNUploadRequest.as_form),
    session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY),
):
    """Upload data files and set model configuration for anisotropic analysis"""
    try:
        # Upload files
        for file in body.files:
            await service.set_data(session_id, file)

        # Set model configuration
        await service.set_model_config(
            session_id, **body.model_dump(exclude={"files"})
        )

        logger.info(
            f"Successfully uploaded {len(body.files)} files and set {body.model_type} model config"
        )
        return CANNResponse(
            status="ok",
            detail=f"Uploaded {len(body.files)} files for {body.model_type} model CANN",
        )

    except DataNotCorrect as e:
        logger.error(f"Data validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
        )
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Upload failed",
        )


@router.post(
    "/fit",
    responses={
        200: {"model": CANNResponse, "description": "Fit successful"},
        400: {
            "model": CANNResponse,
            "description": "No data or invalid configuration",
        },
        500: {"model": CANNResponse, "description": "Fitting failed"},
    },
)
# description="Runs parameter optimization on uploaded anisotropic data using GOH/HOG models.")
async def fit_model(
    service: ServiceDep,
    session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY),
):
    """Fit anisotropic hyperelastic model to uploaded data"""

    try:
        fit_response = await service.fit(session_id)
        logger.info(
            f"Successfully fitted anisotropic model for session {session_id}"
        )

        return CANNResponse(
            status="ok",
            detail=f" fit model CANN",
        )

    except DataNotFound as e:
        logger.error(f"Data not found: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
        )
    except DataNotCorrect as e:
        logger.error(f"Data validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
        )
    except Exception as e:
        logger.error(f"Fitting error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model fitting failed",
        )


@router.post(
    "/get-result",
    responses={
        200: {"model": CANNFitResponse, "description": "Fit successful"},
        400: {
            "model": CANNResponse,
            "description": "No data or invalid configuration",
        },
        500: {"model": CANNResponse, "description": "Fitting failed"},
    },
)
async def get_result(
    service: ServiceDep,
    session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY),
):
    await service.get_result(session_id)

    metrics = [
        {"name": "030_100_Px", "value": 0.0},
        {"name": "030_100_Py", "value": 0.9722890617458267},
        {"name": "050_100_Px", "value": 0.0},
        {"name": "050_100_Py", "value": 0.960843063376389},
    ]

    c1 = [
        6.8104e-04,
        2.4818e-01,
        0.0,
        8.8023e-02,
        8.4343e-01,
        5.5107e-04,
        8.3589e-04,
        1.0451e-03,
        0.0,
        1.0128e00,
        3.7088e-01,
        1.0321e00,
        2.3509e-01,
        0.0,
        2.1102e-01,
        1.0180e00,
        4.2577e-01,
        5.8712e-01,
        1.6765e-01,
        5.4045e-01,
        1.4401e-01,
        1.5263e-01,
        6.9338e-01,
        4.0011e-01,
    ]

    c2 = [
        6.4291e-01,
        4.6590e-04,
        0.0,
        5.4327e-04,
        5.7991e-04,
        1.9919e-01,
        2.4204e-01,
        3.7949e-01,
        0.0,
        3.7588e-01,
        9.4410e-01,
        3.7520e-01,
        2.4517e-03,
        0.0,
        3.2793e-03,
        4.2569e-01,
        3.3745e-01,
        4.0538e-01,
        9.4846e-03,
        4.0257e-03,
        9.0384e-03,
        7.1372e-01,
        8.3327e-02,
        9.6587e-02,
    ]

    plot_data = {
        "name": "IsotropicModelType.NeoHookean fit",
        "x_label": "Stretch λ",
        "y_label": "Stress [MPa]",
        "lines": [
            {
                "name": "Exp P_xx",
                "x": list(range(1, 11)),
                "y": list(range(1, 11)),
            },
            {
                "name": "Model P_xx",
                "x": list(range(1, 11)),
                "y": list(range(1, 11)),
            },
            {
                "name": "Exp P_yy (biax)",
                "x": list(range(1, 11)),
                "y": list(range(1, 11)),
            },
            {
                "name": "Model P_yy (biax)",
                "x": list(range(1, 11)),
                "y": list(range(1, 11)),
            },
        ],
    }

    return {
        "status": "ok",
        "metrics": metrics,
        "parameters": [
            {"name": "c1", "value": c1},
            {"name": "c2", "value": c2},
        ],
        "plot_data": plot_data,
    }


@router.post(
    "/calculate_energy",
    response_class=PlainTextResponse,
    # responses={
    #     200: {"content": {"text/plain": {}}},
    #     404: {"model": IsotropicResponse, "description": "File not found"},
    # },
)
async def calculate_energy(
    server: ServiceDep,
    session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY),
):
    try:
        energy_text: str = await server.calculate_energy(session_id)
        # return PlainTextResponse(content=energy_text, media_type="text/plain")
        return PlainTextResponse(
            energy_text,
            headers={
                "Access-Control-Allow-Credentials": "true",
            },
        )
    # except DataNotFound as e:
    #     raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Error calculating energy: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error calculating energy",
        )


#
# @router.post("/predict", response_model=AnisotropicPredictResponse,
#              responses={
#                  200: {"model": AnisotropicPredictResponse, "description": "Prediction successful"},
#                  400: {"model": AnisotropicResponse, "description": "Model not fitted or invalid data"},
#                  500: {"model": AnisotropicResponse, "description": "Prediction failed"},
#              },
#              description="Performs predictions using fitted anisotropic model on provided data.")
# async def predict_model(
#         service: ServiceDep,
#         file: UploadFile = File(..., description="Prediction data file (.csv)"),
#         session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY)
# ) -> AnisotropicPredictResponse:
#     """Make predictions using fitted anisotropic model"""
#
#     # Validate file format
#     if not file.filename.lower().endswith('.csv'):
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail="Unsupported format. Use .csv files for predictions"
#         )
#
#     try:
#         predict_response = await service.predict(session_id, file)
#         logger.info(f"Successfully made predictions for session {session_id}")
#         return predict_response
#
#     except DataNotFound as e:
#         logger.error(f"Model not found: {e}")
#         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
#     except DataNotCorrect as e:
#         logger.error(f"Data validation error: {e}")
#         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
#
#
# @router.delete("/file/{filename}", status_code=status.HTTP_204_NO_CONTENT,
#                description="Deletes a specific uploaded file.")
# async def delete_file(
#         filename: str,
#         service: ServiceDep,
#         session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY)
# ):
#     """Delete specific uploaded file"""
#
#     try:
#         await service.delete_data(session_id, filename)
#         logger.info(f"Deleted file {filename} for session {session_id}")
#
#     except DataNotFound as e:
#         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
#     except Exception as e:
#         logger.error(f"Error deleting file {filename}: {e}")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="Failed to delete file"
#         )
#
#
# @router.delete("/clear_data", status_code=status.HTTP_204_NO_CONTENT,
#                description="Clears all uploaded data and fitted models for the session.")
# async def clear_all_data(
#         service: ServiceDep,
#         session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY)
# ):
#     """Clear all data for session"""
#
#     try:
#         await service.delete_all_data(session_id)
#         logger.info(f"Cleared all anisotropic data for session {session_id}")
#
#     except Exception as e:
#         logger.error(f"Error clearing data for session {session_id}: {e}")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="Failed to clear data"
#         )
