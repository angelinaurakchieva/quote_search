"""HTTP interface for the quote search project. Run from the project root."""
import logging
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .api import predict
from .emotions import fields
from .search import MAX_K, MAX_QUERY, is_gibberish, supported

WEB = Path(__file__).resolve().parents[1] / "web"
app = FastAPI(title="Поля текста", version="1.0", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")
model_lock = Lock()


class SearchRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    query: str = Field(max_length=MAX_QUERY)
    top_k: int = Field(default=3, ge=1, le=MAX_K)


class Quote(BaseModel):
    text: str
    chapter: str
    work: str
    score: float
    matched_word: str | None = None


class SearchResponse(BaseModel):
    results: list[Quote]


def error(status, code, message):
    return JSONResponse({"error": code, "message": message}, status_code=status)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    if any(e["type"] == "string_too_long" and e["loc"][-1] == "query" for e in exc.errors()):
        return error(400, "text_too_long", "Слишком длинный запрос.")
    return error(400, "invalid_request", f"Передайте строку query и целое top_k от 1 до {MAX_K}.")


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(WEB / "index.html")


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(openapi_url=app.openapi_url, title="API · Поля текста",
                               swagger_js_url="/static/swagger/swagger-ui-bundle.js",
                               swagger_css_url="/static/swagger/swagger-ui.css",
                               swagger_favicon_url="/static/icon.svg")


@app.get("/fields", summary="Словарь эмоциональных полей")
def field_list():
    return fields()


@app.post("/search", response_model=SearchResponse, summary="Найти цитаты из романа",
          responses={400: {"description": "Ошибка ввода"}, 503: {"description": "Модель недоступна"}})
def search(body: SearchRequest):
    if not body.query.strip():
        return error(400, "empty_text", "Введите эмоцию, выражение или описание эпизода.")
    normalized_query = " ".join(body.query.split())
    if len(normalized_query) >= 50:
        return error(400, "text_too_long", "Слишком длинный запрос.")
    if not supported(body.query) or is_gibberish(body.query):
        return error(400, "unsupported_language", "Введите запрос на русском языке.")
    try:
        with model_lock:
            return predict(body.query, body.top_k)
    except Exception:
        logging.getLogger(__name__).exception("Quote search failed")
        return error(503, "model_unavailable", "Поисковая модель недоступна. Проверьте подготовку данных.")


if __name__ == "__main__":
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser(description="Запустить сайт «Поля текста»")
    parser.add_argument("--port", type=int, default=8000)
    uvicorn.run(app, host="127.0.0.1", port=parser.parse_args().port)
