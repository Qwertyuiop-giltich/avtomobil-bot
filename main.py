import base64
import gc
import io
import json
import os
import re
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


# 1. Render portın 1-sekundta ashıw (24/7 UptimeRobot ushın)
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Avtomobil bot is running!")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.getenv("PORT", 10000))
    server = ThreadingHTTPServer(("0.0.0.0", port), HealthHandler)
    server.serve_forever()


if __name__ == "__main__":
    threading.Thread(target=start_health_server, daemon=True).start()

# Render 512 MB Free tarifi ushın RAM sarfın sheklew
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import telebot
from telebot import types
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms
from openai import OpenAI

torch.set_num_threads(1)

# ================== SAZLAWLAR ==================
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
API_KEY = os.getenv("API_KEY", "").strip()
RAW_BASE_URL = os.getenv("BASE_URL", "https://api.router.ai/v1").strip().rstrip("/")
if RAW_BASE_URL and not RAW_BASE_URL.endswith("/v1"):
    RAW_BASE_URL += "/v1"
BASE_URL = RAW_BASE_URL
MODEL_URL = os.getenv("MODEL_URL", "").strip()

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN kiritilmegen! Render Environment ishine BOT_TOKEN qosıń.")

FALLBACK_MODELS = [
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-lite",
    "google/gemini-2.0-flash-001",
    "google/gemini-3-flash-preview",
    "openai/gpt-4o-mini",
    "gpt-4o-mini",
    "openai/gpt-4o",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "car_convnext_tiny.pth")
CLASSES_PATH = os.path.join(BASE_DIR, "car_classes.json")

# Datasetta 92% ten joqarı isenim bolmasa, barlıq fotolardı Gemini Flash tabadı
ONLINE_THRESHOLD = 92.0
DEVICE = torch.device("cpu")
WORKING_MODEL = None

if not os.path.exists(MODEL_PATH):
    if not MODEL_URL:
        raise FileNotFoundError("car_convnext_tiny.pth tabılmadı hám MODEL_URL berilmegen!")
    print("Model faylı GitHub Releases'dan júklenbekte...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model faylı áwmetli júklendi!")

bot = telebot.TeleBot(BOT_TOKEN)
ai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=25.0) if API_KEY else None

# ================== KLASSLARDI JÚKLEW ==================
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    raw_classes = json.load(f)

if isinstance(raw_classes, list):
    class_names = raw_classes
elif isinstance(raw_classes, dict):
    first_key = next(iter(raw_classes))
    if str(first_key).isdigit():
        class_names = [raw_classes[str(i)] for i in range(len(raw_classes))]
    else:
        class_names = [k for k, _ in sorted(raw_classes.items(), key=lambda x: x[1])]

# ================== 1. JERGILIKLI DATASET MODELI ==================
try:
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False, mmap=True)
except Exception:
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
num_classes = checkpoint.get("num_classes", len(class_names)) if isinstance(checkpoint, dict) else len(class_names)

classifier = models.convnext_tiny(weights=None)
classifier.classifier[2] = nn.Linear(classifier.classifier[2].in_features, num_classes)
classifier.load_state_dict(state_dict, assign=True)
classifier.eval()

del checkpoint, state_dict
gc.collect()

cls_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_candidate_models():
    """Serverdegi aktiv Gemini Flash modelleriniń anıq atamasın tabadı."""
    gemini_flash = []
    other_gemini = []
    other_vision = []
    skip_words = ("embedding", "tts", "whisper", "dall-e", "wan", "seedance", "veo", "kling", "flux", "audio", "realtime", "image-generation")

    if ai_client is not None:
        try:
            for m in ai_client.models.list():
                m_id = m.id
                low = m_id.lower()
                if any(s in low for s in skip_words):
                    continue
                if "gemini" in low and "flash" in low:
                    gemini_flash.append(m_id)
                elif "gemini" in low:
                    other_gemini.append(m_id)
                elif any(v in low for v in ("gpt-4o", "gpt-4.1", "qwen-vl", "claude-3", "claude-sonnet")):
                    other_vision.append(m_id)
        except Exception as e:
            print(f"Models list qáteligi: {e}")

    ordered = []
    if WORKING_MODEL:
        ordered.append(WORKING_MODEL)
    for item in gemini_flash + other_gemini + FALLBACK_MODELS + other_vision:
        if item not in ordered:
            ordered.append(item)
    return ordered


def classify_local(pil_img):
    """Dataset ishindegi avtomobillerdi TTA arqalı tekseredi."""
    with torch.inference_mode():
        p1 = torch.softmax(classifier(cls_transform(pil_img).unsqueeze(0)), dim=1)[0]
        p2 = torch.softmax(classifier(cls_transform(ImageOps.mirror(pil_img)).unsqueeze(0)), dim=1)[0]
        probs = (p1 + p2) * 0.5
        top_probs, top_indices = torch.topk(probs, k=3)

    return [(class_names[idx.item()], prob.item() * 100) for prob, idx in zip(top_probs, top_indices)]


def identify_with_gemini_flash(pil_img):
    """Datasetta joq barlıq fotolardı Gemini Flash arqalı anıqlaydı."""
    global WORKING_MODEL
    if ai_client is None:
        return None, "Render Environment ishinde API_KEY kiritilmegen!"

    img_copy = pil_img.copy()
    img_copy.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img_copy.save(buf, format="JPEG", quality=90)
    b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        "Analyze this image. Check if the image depicts any automobile or motor vehicle "
        "(including real-world photos, official studio/catalog photos, or press renders of a car, sedan, SUV, crossover, hatchback, coupe, pickup, van, or bus). "
        "Only if the image does NOT show a car or motor vehicle at all (for example: a flower, animal, person, food, landscape, phone, or text), set is_car to false. "
        "If it shows a car/vehicle, identify its exact make, model, and approximate year/generation "
        "(including global brands, new 2016-2026 models, Chinese EVs/hybrids like AITO, BYD, Zeekr, Li Auto, Chery, Geely, "
        "or regional models like Chevrolet Cobalt, Gentra, Onix, Tracker, Damas, Ravon). "
        "Respond ONLY with raw JSON (no markdown, no explanation): "
        '{"is_car": true, "model": "Make Model (Year)", "confidence": 96.5, '
        '"alternatives": [{"model": "Alternative 1", "confidence": 2.3}, {"model": "Alternative 2", "confidence": 1.1}]}'
    )

    candidates = get_candidate_models()
    last_err = "Gemini Flash modeli tabılmadı"

    for model_name in candidates:
        try:
            response = ai_client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    }
                ],
                temperature=0.1,
                max_tokens=1024,
            )
            raw_text = (response.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            data = json.loads(match.group(0) if match else raw_text)
            WORKING_MODEL = model_name
            print(f"✅ Islegen model: {model_name}")
            return data, None
        except Exception as e:
            last_err = f"{model_name} -> {e}"
            print(f"❌ [{model_name}] qátelik: {e}")

    return None, last_err


def main_keyboard():
    kb = types.ReplyKeyboardMarkup(resize_keyboard=True)
    kb.add(types.KeyboardButton("🚗 Avtomobil súwretin jiberiw"))
    return kb


@bot.message_handler(commands=["start", "help"])
def send_welcome(message):
    bot.send_message(
        message.chat.id,
        "Assalawma áleykum! Maǵan qálegen avtomobil súwretin jiberiń.\n"
        "Men dúnya júzindegi barlıq avtomobil modelleri arasınan onıń markası, modeli hám oqsawlıq procentin anıqlap beremen.",
        reply_markup=main_keyboard(),
    )


@bot.message_handler(func=lambda m: m.text == "🚗 Avtomobil súwretin jiberiw")
def ask_photo(message):
    bot.send_message(message.chat.id, "Avtomobil súwretin jiberiń 📸")


def process_image_bytes(message, image_bytes):
    wait_msg = bot.reply_to(message, "Súwret tekserilmekte...")
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")

        local_results = classify_local(image)
        top1_name, top1_pct = local_results[0]

        if top1_pct < ONLINE_THRESHOLD:
            bot.edit_message_text(
                chat_id=message.chat.id,
                message_id=wait_msg.message_id,
                text="🔎 Avtomobil modeli anıqlanbaqta...",
            )
            gemini_data, api_err = identify_with_gemini_flash(image)

            if gemini_data:
                if not gemini_data.get("is_car", True):
                    bot.edit_message_text(
                        chat_id=message.chat.id,
                        message_id=wait_msg.message_id,
                        text="❌ **Bul mashin emes!**\nSúwrette avtomobil anıqlanbadı. Ótinish, avtomobil súwretin jiberiń.",
                        parse_mode="Markdown",
                    )
                    return

                g_model = gemini_data.get("model", top1_name)
                g_conf = float(gemini_data.get("confidence", 95.0))
                alts = gemini_data.get("alternatives", [])

                reply_text = (
                    f"🚗 **Avtomobil modeli:** {g_model}\n"
                    f"📊 **Oqsawlıq procenti:** {g_conf:.2f}%\n"
                )
                if alts:
                    reply_text += "\n🔎 **Basqa jaqın variantlar:**\n"
                    for rank, alt in enumerate(alts[:2], start=1):
                        reply_text += f"{rank}. {alt.get('model')} — **{float(alt.get('confidence', 0)):.2f}%**\n"

                bot.edit_message_text(
                    chat_id=message.chat.id,
                    message_id=wait_msg.message_id,
                    text=reply_text,
                    parse_mode="Markdown",
                )
                return

            bot.edit_message_text(
                chat_id=message.chat.id,
                message_id=wait_msg.message_id,
                text=(
                    f"⚠️ Gemini Flash menen baylanıs qáteligi:\n`{api_err}`\n\n"
                    f"🚗 **Jergilikli model taxminı:** {top1_name} ({top1_pct:.2f}%)"
                ),
                parse_mode="Markdown",
            )
            return

        reply_text = (
            f"🚗 **Avtomobil modeli:** {top1_name}\n"
            f"📊 **Oqsawlıq procenti:** {top1_pct:.2f}%\n\n"
            f"🔎 **Basqa jaqın variantlar:**\n"
        )
        for rank, (car_name, pct) in enumerate(local_results, start=1):
            reply_text += f"{rank}. {car_name} — **{pct:.2f}%**\n"

        bot.edit_message_text(
            chat_id=message.chat.id,
            message_id=wait_msg.message_id,
            text=reply_text,
            parse_mode="Markdown",
        )
    except Exception as e:
        bot.edit_message_text(
            chat_id=message.chat.id,
            message_id=wait_msg.message_id,
            text=f"Qátelik júz berdi: {e}",
        )
    finally:
        gc.collect()


@bot.message_handler(content_types=["photo"])
def handle_photo(message):
    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded = bot.download_file(file_info.file_path)
    process_image_bytes(message, downloaded)


@bot.message_handler(content_types=["document"])
def handle_document(message):
    if message.document.mime_type and message.document.mime_type.startswith("image/"):
        file_info = bot.get_file(message.document.file_id)
        downloaded = bot.download_file(file_info.file_path)
        process_image_bytes(message, downloaded)
    else:
        bot.reply_to(message, "Ótinish, tek súwret faylın jiberiń.")


if __name__ == "__main__":
    print(f"Bot iske tústi! ({len(class_names)} jergilikli model + Gemini Flash tayar)")
    bot.infinity_polling(skip_pending=True)
