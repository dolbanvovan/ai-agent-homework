import os
import json
import time
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI

app = FastAPI(title="AI Agent Homework")
templates = Jinja2Templates(directory="templates")

# DeepSeek API (совместим с OpenAI SDK)
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
    base_url="https://api.deepseek.com",
)

# Файл для хранения истории (на Render Free диск эфемерный,
# но для домашки этого достаточно — история живёт, пока сервис не заснёт)
HISTORY_FILE = Path("chat_history.json")


def load_history() -> list:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history(history: list) -> None:
    HISTORY_FILE.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    user_message = (body.get("message") or "").strip()
    if not user_message:
        return JSONResponse({"error": "Пустое сообщение"}, status_code=400)

    history = load_history()
    history.append({"role": "user", "content": user_message})

    # Ограничиваем контекст последними 20 сообщениями, чтобы не раздувать запрос
    messages_for_api = history[-20:]

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages_for_api,
            temperature=0.7,
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = f"Ошибка при обращении к DeepSeek API: {e}"

    history.append({"role": "assistant", "content": answer})
    save_history(history)

    return {"answer": answer}


@app.get("/export")
async def export_history():
    """Выгрузка истории чата — пункт домашки."""
    history = load_history()
    return JSONResponse(
        {
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "messages_count": len(history),
            "history": history,
        }
    )


@app.get("/health")
async def health():
    return {"status": "ok", "has_api_key": bool(os.environ.get("DEEPSEEK_API_KEY"))}