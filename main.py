import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

import httpx
from fastapi import FastAPI, Request, Response
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
WEBHOOK_URL = os.environ["WEBHOOK_URL"]  # e.g., https://your-service.onrender.com/webhook
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")


async def ask_free_llm(prompt: str) -> str:
    """
    Example helper calling an OpenAI-compatible free LLM endpoint.
    Replace URL, model name, and payload format with your chosen provider.
    """
    if not LLM_API_KEY:
        return "LLM_API_KEY is not configured."

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": prompt}],
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


def _load_upright_bgr(input_path: Path) -> np.ndarray:
    """Loads an image, applies EXIF orientation if present, and returns BGR for OpenCV."""
    with Image.open(input_path) as img:
        upright = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.array(upright)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def remove_corner_watermark_image(
    input_path: Path,
    output_path: Path,
    box_w_ratio: float = 0.28,
    box_h_ratio: float = 0.08,
) -> Path:
    """
    Cleans a watermark near the bottom-right corner of an upright image.
    Tune `box_w_ratio` and `box_h_ratio` based on sample scans.
    """
    img = _load_upright_bgr(input_path)
    h, w, _ = img.shape

    x1 = max(0, int(w * (1.0 - box_w_ratio)))
    y1 = max(0, int(h * (1.0 - box_h_ratio)))
    x2 = w
    y2 = h

    # Create a mask covering the bottom-right corner box
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255

    # Inpaint using surrounding pixels; TELEA works well for small corner stamps/text
    cleaned = cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cleaned)
    return output_path


def clean_watermark(input_path: Path, output_path: Path) -> Path:
    suffix = input_path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return remove_corner_watermark_image(input_path, output_path)

    # Fallback for unsupported types or PDFs until PDF page rendering is added
    output_path.write_bytes(input_path.read_bytes())
    return output_path

async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message:
        await update.message.reply_text(
            "Send a document/photo to clean, or send text to chat with the LLM."
        )


async def handle_file(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message:
        return

    attachment = message.document or (message.photo[-1] if message.photo else None)
    if not attachment:
        return

    filename = getattr(attachment, "file_name", None) or "scan_input.jpg"
    tg_file = await attachment.get_file()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        in_file = tmp_path / filename
        out_file = tmp_path / f"cleaned_{filename}"

        await tg_file.download_to_drive(custom_path=str(in_file))
        clean_watermark(in_file, out_file)

        with open(out_file, "rb") as f:
            await message.reply_document(document=f, filename=out_file.name)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message or not message.text:
        return

    reply = await ask_free_llm(message.text)
    await message.reply_text(reply[:4000])


ptb_app = Application.builder().token(BOT_TOKEN).updater(None).build()
ptb_app.add_handler(CommandHandler("start", start_cmd))
ptb_app.add_handler(MessageHandler(filters.Document.ALL | filters.PHOTO, handle_file))
ptb_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))


@asynccontextmanager
async def lifespan(app: FastAPI):
    await ptb_app.initialize()
    await ptb_app.bot.set_webhook(url=WEBHOOK_URL)
    await ptb_app.start()
    yield
    await ptb_app.stop()
    await ptb_app.shutdown()


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def health():
    return {"status": "ok"}


@app.post("/webhook")
async def telegram_webhook(request: Request):
    data = await request.json()
    update = Update.de_json(data, ptb_app.bot)
    await ptb_app.process_update(update)
    return Response(status_code=200)