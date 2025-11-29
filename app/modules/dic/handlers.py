import base64
import csv
import io
import logging
import random
from datetime import timedelta, datetime
from typing import Annotated

from PIL import Image, ImageDraw
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Cookie,
)
from starlette import status
from starlette.responses import StreamingResponse

from app.auth.handlers import get_session_data
from app.modules.dic.dic_dependency import (
    get_dic_service,
)
from app.modules.dic.service import DICService
from app.modules.dic.shema import DICResponse, DICUploadRequest
from app.settings import settings

router = APIRouter(
    prefix="/modules/dic",
    tags=["DIC"],
    dependencies=[Depends(get_session_data)],
)


ServiceDep = Annotated[DICService, Depends(get_dic_service)]


@router.post(
    "/dic/analyze-series",
    response_model=DICResponse,
    responses={
        200: {"model": DICResponse, "description": "Upload successful"},
        # 400: {
        #     "model": HTTPException,
        #     "description": "Invalid file or parameters"},
    },
    description="Uploads model files (.tif) for DIC processing.",
)
async def analyze_series(
    service: ServiceDep,
    body: DICUploadRequest = Depends(DICUploadRequest.as_form),
    session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY),
) -> DICResponse:
    """
    Принимает Reference и Deformed изображения.
    Возвращает session_id для последующего получения результатов.
    """

    if len(body.deformed) > 30:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Max 30 deformed frames allowed",
        )

    if len(body.deformed) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least 1 deformed image required",
        )
    logging.info(f"{body.model_dump=}")
    await service.set_model_config(
        session_id, **body.model_dump(exclude={"reference", "deformed"})
    )

    return DICResponse(status="ok", detail=f"Uploaded  files model DIC")


@router.post("/get-csv")
async def download_csv(
    session_id: str = Cookie(alias=settings.COOKIE_SESSION_ID_KEY),
):
    """
    GET endpoint который возвращает CSV файл с рандомными данными.
    """

    # Генерируем рандомные данные
    data = []
    for i in range(1, 11):  # 10 записей
        random_date = datetime.now() - timedelta(days=random.randint(0, 365))

        record = {
            "id": i,
            "name": random.choice(
                ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace"]
            ),
            "email": f"user{i}@example.com",
            "age": random.randint(18, 70),
            "city": random.choice(
                ["Moscow", "SPb", "Kazan", "Novosibirsk", "Yekaterinburg"]
            ),
            "salary": random.randint(30000, 150000),
            "date": random_date.strftime("%Y-%m-%d"),
            "status": random.choice(["Active", "Inactive", "Pending"]),
        }
        data.append(record)

    # Создаем CSV в памяти
    fieldnames = [
        "id",
        "name",
        "email",
        "age",
        "city",
        "salary",
        "date",
        "status",
    ]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames)

    # Пишем заголовок и данные
    writer.writeheader()
    writer.writerows(data)

    # Сбрасываем позицию на начало
    output.seek(0)

    # Возвращаем как StreamingResponse
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=data.csv"},
    )


def hex_to_rgb(hex_color):
    """Конвертирует hex цвет в RGB"""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def generate_image_base64(width, height, color_hex, text):
    """Генерирует изображение и возвращает в base64"""
    rgb_color = hex_to_rgb(color_hex)

    # Создаем изображение
    image = Image.new("RGB", (width, height), rgb_color)
    draw = ImageDraw.Draw(image)

    # Рисуем текст в центре
    try:
        font = Image.font.load_default()
    except:
        font = None

    # Вычисляем цвет текста (инверсия фона)
    brightness = sum(rgb_color) // 3
    text_color = (255, 255, 255) if brightness < 128 else (0, 0, 0)

    # Рисуем текст в центре
    draw.text((width // 3, height // 2), text, fill=text_color, font=font)

    # Конвертируем в base64
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@router.post("/get-images")
async def get_generated_images(
    session_id=Cookie(alias=settings.COOKIE_SESSION_ID_KEY),
):
    """Get result image DIC"""

    colors = [
        "FF6B6B",
        "4ECDC4",
        "45B7D1",
        "FFA07A",
        "98D8C8",
        "6C5CE7",
        "A29BFE",
        "74B9FF",
        "81ECEC",
        "FFD93D",
    ]

    images = []
    title = [
        "displacement_y",
        "displacement_x",
        "deformationgradient_x",
        "deformationgradient_y",
        "deformationgradient_xy",
    ]

    for i in range(0, 5):
        width = random.randint(400, 800)
        height = random.randint(300, 600)
        color = random.choice(colors)

        base64_data = generate_image_base64(width, height, color, f"{title[i]}")

        images.append(
            {
                "id": i,
                "title": title[i],
                "base64_data": base64_data,
            }
        )

    return {"count": len(images), "images": images}
