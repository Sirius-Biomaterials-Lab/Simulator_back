from enum import Enum
from typing import Annotated, Literal, Optional, List

from fastapi import UploadFile, Form, File
from pydantic import BaseModel, field_validator, model_validator, Field


class CANNResponse(BaseModel):
    """Standard response model for anisotropic operations"""

    status: str = Field(default="error", description="Operation status")
    detail: Optional[str] = Field(
        None, description="Additional details or error message"
    )


class CANNParameterValue(BaseModel):
    """Model for optimized parameter values"""

    name: str = Field(..., description="Parameter name")
    value: float = Field(..., description="Parameter value")


class CANNMetric(BaseModel):
    """Model for evaluation metrics"""

    name: str = Field(..., description="Metric name")
    value: Optional[float] = Field(..., description="Metric value")


class CANNPlotLine(BaseModel):
    """Model for plot line data"""

    name: str = Field(..., description="Line name")
    x: List[float] = Field(..., description="X coordinates")
    y: List[float] = Field(..., description="Y coordinates")


class CANNPlotData(BaseModel):
    """Model for plot data"""

    title: str = Field(..., description="Plot title")
    x_label: str = Field(..., description="X-axis label")
    y_label: str = Field(..., description="Y-axis label")
    lines: List[CANNPlotLine] = Field(..., description="Plot lines")


class CANNFitResponse(BaseModel):
    status: str = Field(default="ok", description="Operation status")
    parameters: List[CANNParameterValue] = Field(
        ..., description="Optimized parameters"
    )
    metrics: List[CANNMetric] = Field(..., description="Evaluation metrics")
    plot_data: CANNPlotData = Field(..., description="Plot data")


class ActivationFunction(str, Enum):
    linear = "linear"
    exp = "exp"
    ln = "ln"


class CANNUploadRequest(BaseModel):
    model_type: Literal["isotropic", "anisotropic"]
    activation_functions: List[ActivationFunction]
    polynomial_degree: Annotated[int, Form()]
    init_alpha: Annotated[Optional[float], Form()] = None
    epochs: Annotated[Optional[int], Form()] = None
    batch_size: Annotated[Optional[int], Form()] = None
    files: List[UploadFile]

    @model_validator(mode="after")
    def _require_alpha_for_anisotropic(self):
        if self.model_type == "anisotropic" and self.init_alpha is None:
            raise ValueError(
                "init_alpha обязателен для anisotropic (в диапазоне 0..1)."
            )
        return self

    @field_validator("batch_size")
    @classmethod
    def _batch_is_power_of_two(cls, v: Optional[int]) -> Optional[int]:
        if v is not None:
            if v <= 0 or (v & (v - 1)) != 0:
                raise ValueError(
                    "batch_size должен быть степенью двойки (2**n)."
                )
        return v

    @classmethod
    def as_form(
        cls,
        model_type: Annotated[Literal["isotropic", "anisotropic"], Form(...)],
        activation_functions: Annotated[List[ActivationFunction], Form(...)],
        files: Annotated[List[UploadFile], File(...)],
        polynomial_degree: Annotated[float, Form()],
        init_alpha: Annotated[Optional[float], Form()] = None,
        epochs: Annotated[Optional[int], Form()] = None,
        batch_size: Annotated[Optional[int], Form()] = None,
    ):
        return cls(
            model_type=model_type,
            activation_functions=activation_functions,
            polynomial_degree=polynomial_degree,
            init_alpha=init_alpha,
            epochs=epochs,
            batch_size=batch_size,
            files=files,
        )
