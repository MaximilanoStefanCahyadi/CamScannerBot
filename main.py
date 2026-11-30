import asyncio
import base64
import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import httpx
import numpy as np
from fastapi import FastAPI, Request, Response
from PIL import Image, ImageOps
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
WEBHOOK_URL = os.environ["WEBHOOK_URL"]  # e.g., https://camscannerbot.onrender.com/webhook
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY", "")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
TEXT_MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"


def _load_upright_bgr(image_path: Path) -> np.ndarray:
    """Loads an image, applies EXIF orientation if present, and returns BGR for OpenCV."""
    with Image.open(image_path) as img:
        upright = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.array(upright)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _encode_jpeg_base64_from_bgr(bgr: np.ndarray, max_dim: int = 1280) -> str:
    """Resizes a copy for vision detection so payload size and latency stay low."""
    h, w, _ = bgr.shape
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        resized = cv2.resize(
            bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = bgr

    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode image to JPEG for vision detection.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


async def ask_text_llm(prompt: str) -> str:
    """Calls Groq's text chat endpoint using openai/gpt-oss-20b."""
    if not GROQ_API_KEY:
        return "GROQ_API_KEY (or LLM_API_KEY) is not configured."

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": TEXT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(GROQ_CHAT_URL, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


async def detect_watermark_box_norm(bgr: np.ndarray) -> list[int] | None:
    """
    Uses Groq's multimodal model (qwen/qwen3.8-27b) to locate any CamScanner watermark
    and return normalized [x1, y1, x2, y2] coordinates in 0..1000.
    """
    if not GROQ_API_KEY:
        return None

    b64_img = _encode_jpeg_base64_from_bgr(bgr)
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": VISION_MODEL,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Find any 'Scanned with CamScanner' watermark, badge, or text on this page. "
                            "Return JSON ONLY in this format: "
                            "{\"found\": true, \"box\": [x1, y1, x2, y2]} "
                            "where x1, y1, x2, y2 are integers from 0 to 1000. "
                            "If none is visible, return {\"found\": false, \"box\": null}."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                    },
                ],
            }
        ],
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(GROQ_CHAT_URL, headers=headers, json=payload)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]

    parsed = json.loads(content)
    box = parsed.get("box")
    if parsed.get("found") and isinstance(box, list) and len(box) == 4:
        return [int(v) for v in box]
    return None


def _inpaint_box(bgr: np.ndarray, box_norm: list[int] | None, pad_px: int = 8) -> np.ndarray:
    """
    Inpaints the detected watermark box in pixel space, or falls back to a
    bottom-right corner box when vision detection returns nothing.
    """
    h, w, _ = bgr.shape

    if box_norm is not None:
        nx1, ny1, nx2, ny2 = box_norm
        x1 = max(0, int(min(nx1, nx2) / 1000.0 * w) - pad_px)
        y1 = max(0, int(min(ny1, ny2) / 1000.0 * h) - pad_px)
        x2 = min(w, int(max(nx1, nx2) / 1000.0 * w) + pad_px)
        y2 = min(h, int(max(ny1, ny2) / 1000.0 * h) + pad_px)
    else:
        # Fallback: bottom-right corner region
        x1 = max(0, int(w * 0.72) - pad_px)
        y1 = max(0, int(h * 0.92) - pad_px)
        x2 = w
        y2 = h

    if x2 <= x1 or y2 <= y1:
        return bgr

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return cv2.inpaint(bgr, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


async def clean_image_file(input_path: Path, output_path: Path) -> Path:
    """Detects watermark with vision LLM (with bottom-right fallback) and inpaints with OpenCV."""
    bgr = _load_upright_bgr(input_path)
    try:
        box_norm = await detect_watermark_box_norm(bgr)
    except Exception:
        box_norm = None

    cleaned = _inpaint_box(bgr, box_norm)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save preserving requested extension when possible
    ext = output_path.suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        output_path = output_path.with_suffix(".jpg")

    cv2.imwrite(str(output_path), cleaned)
    return output_path


async def clean_pdf_file(input_path: Path, output_path: Path, dpi: int = 150) -> Path:
    """Renders each PDF page to an image, cleans the watermark, and rebuilds the PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_doc = fitz.open()

    with fitz.open(input_path) as src_doc:
        for page in src_doc:
            pix = page.get_pixmap(dpi=dpi)
            img_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.cvtColor(img_arr, cv2.COLOR_GRAY2BGR)

            try:
                box_norm = await detect_watermark_box_norm(bgr)
            except Exception:
                box_norm = None

            cleaned_bgr = _inpaint_box(bgr, box_norm)
            cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
            ok, png_bytes = cv2.imencode(".png", cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("Failed to encode cleaned PDF page.")

            new_page = out_doc.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=png_bytes.tobytes())

    out_doc.save(str(output_path))
    out_doc.close()
    return output_path


async def clean_file(input_path: Path, output_path: Path) -> Path:
    """Routes image and PDF inputs to their respective cleanup pipelines."""
    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        return await clean_pdf_file(input_path, output_path)
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return await clean_image_file(input_path, output_path)

    # Fallback if an image was sent without a standard extension
    try:
        return await clean_image_file(input_path, output_path.with_suffix(".jpg"))
    except Exception:
        output_path.write_bytes(input_path.read_bytes())
        return output_path


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message:
        await update.message.reply_text(
            "Send a scanned image or PDF to remove the CamScanner watermark, "
            "or send text to chat with the LLM."
        )


async def handle_file(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message:
        return

    attachment = message.document or (message.photo[-1] if message.photo else None)
    if not attachment:
        await message.reply_text("Please send a PDF or image file.")
        return

    filename = getattr(attachment, "file_name", None) or "scan_input.jpg"
    tg_file = await attachment.get_file()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        in_file = tmp_path / filename
        out_file = tmp_path / f"cleaned_{filename}"

        await tg_file.download_to_drive(custom_path=str(in_file))
        await message.reply_text("Cleaning watermark...")

        try:
            processed_path = await clean_file(in_file, out_file)
            with open(processed_path, "rb") as f:
                await message.reply_document(document=f, filename=processed_path.name)
        except Exception as exc:
            await message.reply_text(f"Error processing file: {exc}")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message or not message.text:
        return

    try:
        reply = await ask_text_llm(message.text)
    except Exception as exc:
        reply = f"LLM error: {exc}"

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