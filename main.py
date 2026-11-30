import asyncio
import base64
import json
import logging
import os
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from PIL import Image, ImageOps
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("camscanner-bot")

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
WEBHOOK_URL = os.environ["WEBHOOK_URL"]  # e.g. https://yourbot.onrender.com/webhook
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET")  # optional, A-Z a-z 0-9 _ -
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY", "")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
TEXT_MODEL = os.environ.get("TEXT_MODEL", "openai/gpt-oss-20b")
VISION_MODEL = os.environ.get("VISION_MODEL", "qwen/qwen3.8-27b")  # verify in the Groq console

# Where the watermark can live, as fractions of the page: (x0, y0, x1, y1).
# Used when the vision model fails. Only dark "ink" inside it is removed, not the whole box.
FALLBACK_BOX = (0.0, 0.90, 1.0, 1.0)
BOTTOM_FRACTION = 0.30      # the vision model only sees the bottom 30% of the page (higher effective resolution)
INK_THRESHOLD = 22          # how much darker than local paper a pixel must be to count as watermark
MIN_DPI, MAX_DPI = 150, 250
JPEG_QUALITY = 90
MAX_FILE_BYTES = 20 * 1024 * 1024  # Bot API download limit
MAX_DETECT_ATTEMPTS = 3     # pages to try before giving up on the vision model for a document
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

JOB_SLOTS = asyncio.Semaphore(2)  # keep memory in check on small Render instances


# --------------------------------------------------------------------------- helpers
def _load_upright_bgr(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as img:
        rgb = np.array(ImageOps.exif_transpose(img).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _encode_jpeg(bgr: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return buf.tobytes()


def _to_b64_jpeg(bgr: np.ndarray, max_dim: int = 1600) -> str:
    h, w = bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return base64.b64encode(_encode_jpeg(bgr, 88)).decode()


async def ask_text_llm(prompt: str) -> str:
    if not GROQ_API_KEY:
        return "GROQ_API_KEY (or LLM_API_KEY) is not configured."
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": TEXT_MODEL, "messages": [{"role": "user", "content": prompt}]}
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(GROQ_CHAT_URL, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------- detection (vision LLM)
def _parse_box(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning models may emit this
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    data = json.loads(m.group(0))
    box = data.get("box")
    if data.get("found") and isinstance(box, list) and len(box) == 4:
        x1, y1, x2, y2 = [max(0, min(1000, int(v))) for v in box]
        if x2 > x1 and y2 > y1:
            return x1, y1, x2, y2
    return None


async def detect_watermark_box(bgr: np.ndarray):
    """
    Asks the vision model to locate the watermark in the BOTTOM part of the page only.
    Returns (x0, y0, x1, y1) as fractions of the full page, or None.
    """
    if not GROQ_API_KEY:
        return None

    h = bgr.shape[0]
    crop = bgr[int(h * (1 - BOTTOM_FRACTION)):]
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": VISION_MODEL,
        "temperature": 0,
        "max_tokens": 1024,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    "This image is the bottom part of a scanned document page. Find the "
                    "'Scanned with CamScanner' watermark (a small logo plus text). Return JSON ONLY: "
                    '{"found": true, "box": [x1, y1, x2, y2]} where the integers are 0-1000 relative '
                    "to THIS image (x1,y1 = top-left, x2,y2 = bottom-right). Draw the box around the "
                    "logo and the text. If it is not visible return "
                    '{"found": false, "box": null}.')},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_to_b64_jpeg(crop)}"}},
            ],
        }],
    }
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(GROQ_CHAT_URL, headers=headers, json=payload)
    if resp.status_code != 200:
        log.warning("Groq vision returned %s: %s", resp.status_code, resp.text[:300])
        return None

    content = resp.json()["choices"][0]["message"]["content"] or ""
    box = _parse_box(content)
    if box is None:
        log.info("Vision model found no watermark. Raw reply: %s", content[:200])
        return None

    x1, y1, x2, y2 = (v / 1000.0 for v in box)
    if (x2 - x1) > 0.9 and (y2 - y1) > 0.6:  # box covers the whole crop: not a real detection
        log.info("Rejected implausible box %s", box)
        return None

    top = 1 - BOTTOM_FRACTION  # map crop coords back to page coords
    result = (x1, top + y1 * BOTTOM_FRACTION, x2, top + y2 * BOTTOM_FRACTION)
    log.info("Watermark box (page fractions): %s", tuple(round(v, 3) for v in result))
    return result


async def _safe_detect(bgr: np.ndarray):
    try:
        return await detect_watermark_box(bgr)
    except Exception:
        log.exception("Watermark detection failed")
        return None


# --------------------------------------------------------------------------- raster removal
def remove_watermark(bgr: np.ndarray, box) -> np.ndarray:
    """
    Inpaints only the dark ink inside `box` (padded), not the whole rectangle.
    Paper texture and anything light is left untouched, so there is no visible smear patch.
    """
    h, w = bgr.shape[:2]
    fx0, fy0, fx1, fy1 = box
    padx, pady = int(0.03 * w), int(0.012 * h)
    x0, x1 = max(0, int(fx0 * w) - padx), min(w, int(fx1 * w) + padx)
    y0, y1 = max(0, int(fy0 * h) - pady), min(h, int(fy1 * h) + pady)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return bgr

    roi = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Estimate the paper: a big morphological closing erases dark features smaller than the kernel
    # (text strokes, the logo), leaving the local background.
    k = max(25, int(w * 0.07)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    ink = cv2.subtract(background, gray)

    mask = (ink > INK_THRESHOLD).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)  # swallow anti-aliased edges
    if not mask.any():
        return bgr

    out = bgr.copy()
    out[y0:y1, x0:x1] = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA)
    return out


# --------------------------------------------------------------------------- structural removal (PDF)
def strip_structural(page) -> bool:
    """
    If the watermark is real text or a small image object, redact it. The rest of the page stays
    untouched (no re-rasterising). Returns True if anything was removed.
    """
    changed = False
    page_w, page_h = page.rect.width, page.rect.height

    hits = page.search_for("Scanned with CamScanner")
    for r in hits:
        page.add_redact_annot(fitz.Rect(r.x0 - r.height * 3, r.y0 - 3, r.x1 + 3, r.y1 + 3), fill=(1, 1, 1))
        changed = True
    if not hits:
        for r in page.search_for("CamScanner"):
            page.add_redact_annot(
                fitz.Rect(r.x0 - r.width * 2.2 - r.height * 3, r.y0 - 3, r.x1 + 3, r.y1 + 3), fill=(1, 1, 1)
            )
            changed = True

    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        if (y1 - y0) < page_h * 0.08 and (x1 - x0) < page_w * 0.6 and y0 > page_h * 0.85:
            page.add_redact_annot(fitz.Rect(info["bbox"]), fill=(1, 1, 1))
            changed = True

    if changed:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
    return changed


def _page_dpi(page) -> int:
    """Render at the scan's native resolution (clamped) instead of a blurry fixed 150 DPI."""
    best = 0.0
    for info in page.get_image_info():
        bw = info["bbox"][2] - info["bbox"][0]
        if bw > 0:
            best = max(best, info["width"] / bw * 72)
    return int(min(MAX_DPI, max(MIN_DPI, best or MIN_DPI)))


def _render_page(page) -> np.ndarray:
    pix = page.get_pixmap(dpi=_page_dpi(page), colorspace=fitz.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- pipelines
async def clean_image_file(input_path: Path, output_path: Path) -> Path:
    bgr = _load_upright_bgr(input_path)
    box = await _safe_detect(bgr)
    cleaned = await asyncio.to_thread(remove_watermark, bgr, box or FALLBACK_BOX)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() not in IMAGE_EXTS:
        output_path = output_path.with_suffix(".jpg")
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if output_path.suffix.lower() in {".jpg", ".jpeg"} else []
    cv2.imwrite(str(output_path), cleaned, params)
    return output_path


async def clean_pdf_file(input_path: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_doc = fitz.open()
    box, attempts = None, 0

    with fitz.open(input_path) as src_doc:
        for page in src_doc:
            # 1) lossless path: watermark is a real text/image object
            if await asyncio.to_thread(strip_structural, page):
                out_doc.insert_pdf(src_doc, from_page=page.number, to_page=page.number)
                continue

            # 2) raster path: watermark is baked into the scan
            bgr = await asyncio.to_thread(_render_page, page)
            if box is None and attempts < MAX_DETECT_ATTEMPTS:
                attempts += 1
                box = await _safe_detect(bgr)  # position is the same on every page, so find it once

            cleaned = await asyncio.to_thread(remove_watermark, bgr, box or FALLBACK_BOX)
            jpg = await asyncio.to_thread(_encode_jpeg, cleaned)
            new_page = out_doc.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=jpg)

    out_doc.save(str(output_path), garbage=3, deflate=True)
    out_doc.close()
    return output_path


async def clean_file(input_path: Path, output_path: Path) -> Path:
    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        return await clean_pdf_file(input_path, output_path)
    return await clean_image_file(input_path, output_path)


# --------------------------------------------------------------------------- Telegram handlers
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message:
        await update.message.reply_text(
            "Send a scanned PDF or image to remove the CamScanner watermark "
            "(send images as a *file* to avoid Telegram's compression), "
            "or send text to chat with the LLM.",
            parse_mode="Markdown",
        )


async def handle_file(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message:
        return

    attachment = message.document or (message.photo[-1] if message.photo else None)
    if not attachment:
        await message.reply_text("Please send a PDF or image file.")
        return
    if attachment.file_size and attachment.file_size > MAX_FILE_BYTES:
        await message.reply_text("Telegram bots can only download files up to 20 MB.")
        return

    filename = Path(getattr(attachment, "file_name", None) or "scan_input.jpg").name
    status = await message.reply_text("Cleaning watermark…")

    async with JOB_SLOTS:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_file = Path(tmpdir) / filename
            out_file = Path(tmpdir) / f"cleaned_{filename}"
            try:
                tg_file = await attachment.get_file()
                await tg_file.download_to_drive(custom_path=str(in_file))
                processed = await clean_file(in_file, out_file)
                with open(processed, "rb") as f:
                    await message.reply_document(document=f, filename=processed.name)
                await status.delete()
            except Exception as exc:
                log.exception("Processing failed")
                await status.edit_text(f"Error processing file: {exc}")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message or not message.text:
        return
    try:
        reply = await ask_text_llm(message.text)
    except Exception as exc:
        reply = f"LLM error: {exc}"
    await message.reply_text(reply[:4000])


# concurrent_updates: a long PDF job must not block every other chat
ptb_app = Application.builder().token(BOT_TOKEN).updater(None).concurrent_updates(True).build()
ptb_app.add_handler(CommandHandler("start", start_cmd))
ptb_app.add_handler(MessageHandler(filters.Document.ALL | filters.PHOTO, handle_file))
ptb_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))


@asynccontextmanager
async def lifespan(app: FastAPI):
    await ptb_app.initialize()
    await ptb_app.bot.set_webhook(url=WEBHOOK_URL, secret_token=WEBHOOK_SECRET)
    await ptb_app.start()
    yield
    await ptb_app.stop()
    await ptb_app.shutdown()


app = FastAPI(lifespan=lifespan)


@app.api_route("/", methods=["GET", "HEAD"])
async def health():
    return {"status": "ok"}


@app.post("/webhook")
async def telegram_webhook(request: Request):
    if WEBHOOK_SECRET and request.headers.get("X-Telegram-Bot-Api-Secret-Token") != WEBHOOK_SECRET:
        raise HTTPException(status_code=403)
    update = Update.de_json(await request.json(), ptb_app.bot)
    # Queue and return immediately. Awaiting process_update here keeps the request open for the whole
    # job, Telegram times out, re-sends the update, and you process the same file twice.
    await ptb_app.update_queue.put(update)
    return Response(status_code=200)