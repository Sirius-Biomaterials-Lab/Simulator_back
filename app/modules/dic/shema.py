from enum import Enum
from typing import Annotated, Literal, Optional, List, Union

from fastapi import UploadFile, Form, File
from pydantic import BaseModel, field_validator, model_validator, Field, conlist


class DICUploadRequest(BaseModel):
    type_curve: Literal["q4", "spline"]
    deg_e: int
    deg_n: int
    reference: UploadFile
    deformed: List[UploadFile]

    @classmethod
    def as_form(
        cls,
        type_curve: Annotated[Literal["q4", "spline"], Form(...)],
        deg_e: Annotated[int, Form(...)],
        deg_n: Annotated[int, Form(...)],
        reference: Annotated[UploadFile, File(...)],
        deformed: Annotated[List[UploadFile], File(...)],
    ):
        return cls(
            type_curve=type_curve,
            deg_e=deg_e,
            deg_n=deg_n,
            reference=reference,
            deformed=deformed,
        )


class DICResponse(BaseModel):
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

    name: str = Field(..., description="Plot title")
    x_label: str = Field(..., description="X-axis label")
    y_label: str = Field(..., description="Y-axis label")
    lines: List[CANNPlotLine] = Field(..., description="Plot lines")


class CANNGetResultResponse(BaseModel):
    status: str = Field(default="ok", description="Operation status")
    parameters: List[CANNParameterValue] = Field(
        ..., description="Optimized parameters"
    )
    metrics: List[CANNMetric] = Field(..., description="Evaluation metrics")
    plot_data: list[CANNPlotData] = Field(..., description="Plot data")


class ActivationFunction(str, Enum):
    linear = "linear"
    exp = "exp"
    ln = "ln"


class CANNUploadRequest(BaseModel):
    model_type: Literal["isotropic", "anisotropic"]
    # хотя бы 1, без дублей — валидатор ниже это обеспечит
    activation_functions: conlist(ActivationFunction, min_length=1)
    polynomial_degree: int
    init_alpha: Optional[float] = None
    epochs: Optional[int] = None
    batch_size: Optional[int] = None
    files: List[UploadFile]

    @field_validator("activation_functions", mode="before")
    @classmethod
    def _parse_activation_functions(cls, v):
        """
        Допускаем форматы:
        - "linear,exp" (одна строка с запятыми)
        - ["linear", "exp"] (повторяющиеся поля в multipart)
        - ["linear,exp"] (редкий кейс: один элемент со запятыми)
        - '["linear","exp"]' (JSON-строка)
        """
        if v is None:
            return v

        # уже список enum'ов или строк — оставим как есть (почистим ниже)
        if isinstance(v, list):
            if len(v) == 1 and isinstance(v[0], str) and ("," in v[0]):
                v = v[0]  # превратим в строку, ниже разобьём по запятым
            else:
                items = []
                for item in v:
                    if isinstance(item, str) and "," in item:
                        items.extend(
                            [s.strip() for s in item.split(",") if s.strip()]
                        )
                    else:
                        items.append(item)
                v = items

        # строка — делим по запятым; возможно это JSON-строка
        if isinstance(v, str):
            s = v.strip()
            # пробуем как JSON-массив
            if s.startswith("[") and s.endswith("]"):
                try:
                    import json

                    arr = json.loads(s)
                    if isinstance(arr, list):
                        v = arr
                    else:
                        v = [s]
                except Exception:
                    v = [s]
            else:
                v = [seg.strip() for seg in s.split(",") if seg.strip()]

        # теперь v должен быть списком строк/enum'ов
        # приводим к enum + убираем дубликаты, сохраняя порядок
        seen = set()
        out = []
        for item in v:
            if not isinstance(item, ActivationFunction):
                try:
                    item = ActivationFunction(item)
                except ValueError:
                    allowed = ", ".join([a.value for a in ActivationFunction])
                    raise ValueError(
                        f"Неизвестная функция активации '{item}'. Допустимы: {allowed}."
                    )
            if item not in seen:
                seen.add(item)
                out.append(item)

        if not out:
            raise ValueError("activation_functions: список пуст.")
        return out

    # ---------------------------------------------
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

    @field_validator("activation_functions")
    @classmethod
    def _unique_afs(
        cls, v: List[ActivationFunction]
    ) -> List[ActivationFunction]:
        # убираем дубликаты, сохраняя порядок
        seen = set()
        unique = []
        for x in v:
            if x not in seen:
                unique.append(x)
                seen.add(x)
        return unique

    @classmethod
    def as_form(
        cls,
        model_type: Annotated[Literal["isotropic", "anisotropic"], Form(...)],
        activation_functions: Annotated[Union[str, List[str]], Form(...)],
        files: Annotated[List[UploadFile], File(...)],
        polynomial_degree: Annotated[int, Form(...)],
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
