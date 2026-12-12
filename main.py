import base64
import gc
import io
import json
import os
import re
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer


# 1. Render portini 1-soniyadayoq ochish
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Avtomobil bot is running!")

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.getenv("PORT", 10000))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    server.serve_forever()


if __name__ == "__main__":
    threading.Thread(target=start_health_server, daemon=True).start()

# RAM sarfini minimallashtirish (Render 512 MB Free tarifi uchun)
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
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
API_KEY = os.getenv("API_KEY", "")
BASE_URL = os.getenv("BASE_URL", "https://api.router.ai/v1")
MODEL_URL = os.getenv("MODEL_URL", "")

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN kiritilmegen!")

FALLBACK_VISION_MODELS = [
    "google/gemini-2.5-flash",
    "gemini-2.5-flash",
    "openai/gpt-4o-mini",
    "gpt-4o-mini",
    "google/gemini-2.0-flash",
    "gemini-2.0-flash",
    "openai/gpt-4o",
    "gpt-4o",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "car_convnext_tiny.pth")
CLASSES_PATH = os.path.join(BASE_DIR, "car_classes.json")

ONLINE_THRESHOLD = 65.0
MIN_CAR_THRESHOLD = 15.0
DEVICE = torch.device("cpu")

if not os.path.exists(MODEL_PATH):
    if not MODEL_URL:
        raise FileNotFoundError("car_convnext_tiny.pth tabılmadı hám MODEL_URL berilmegen!")
    print("Model faylı GitHub Releases'dan júklenbekte...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model faylı áwmetli júklendi!")

bot = telebot.TeleBot(BOT_TOKEN)
ai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if API_KEY else None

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

# ================== JERGILIKLI KLASSIFIKATOR ==================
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


def get_available_vision_models():
    if ai_client is None:
        return []
    discovered = []
    skip_words = ("embedding", "tts", "whisper", "dall-e", "wan", "seedance", "veo", "kling", "flux", "audio", "realtime")
    vision_words = ("gemini", "gpt-4o", "gpt-4.1", "claude-3", "claude-sonnet", "qwen-vl", "vl", "vision")
    try:
        for m in ai_client.models.list():
            m_id = m.id
            low = m_id.lower()
            if any(s in low for s in skip_words):
                continue
            if any(v in low for v in vision_words):
                discovered.append(m_id)
    except Exception:
        pass

    for fb in FALLBACK_VISION_MODELS:
        if fb not in discovered:
            discovered.append(fb)
    return discovered


def classify_local(pil_img):
    with torch.inference_mode():
        p1 = torch.softmax(classifier(cls_transform(pil_img).unsqueeze(0)), dim=1)[0]
        p2 = torch.softmax(classifier(cls_transform(ImageOps.mirror(pil_img)).unsqueeze(0)), dim=1)[0]
        probs = (p1 + p2) * 0.5
        top_probs, top_indices = torch.topk(probs, k=3)

    return [(class_names[idx.item()], prob.item() * 100) for prob, idx in zip(top_probs, top_indices)]


def identify_car_universal(pil_img):
    if ai_client is None:
        return None, "API_KEY kiritilmegen"

    img_copy = pil_img.copy()
    img_copy.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img_copy.save(buf, format="JPEG", quality=88)
    b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        "Analyze this image carefully. First check if the image contains a real car/vehicle (exterior view of an automobile, SUV, truck, or bus). "
        "If the image does NOT contain a vehicle (for example: flower, animal, person, food, landscape, object, or text), set is_car to false. "
        "If it IS a vehicle, identify the exact car make, model, and approximate generation/year "
        "(including global brands, new 2016-2026 models, or regional models like Chevrolet Cobalt, Gentra, Onix, Damas, BYD, Ravon). "
        "Return ONLY valid JSON in this exact format without markdown or extra text: "
        '{"is_car": true, "model": "Make Model (Year)", "confidence": 95.5, '
        '"alternatives": [{"model": "Alternative 1", "confidence": 3.0}, {"model": "Alternative 2", "confidence": 1.2}]}'
    )

    models_to_try = get_available_vision_models()
    last_err = "Vision model tabılmadı"

    for model_name in models_to_try:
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
                max_tokens=300,
            )
            raw_text = response.choices[0].message.content.strip()
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            data = json.loads(match.group(0) if match else raw_text)
            return data, None
        except Exception as e:
            last_err = f"{model_name} -> {e}"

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

        if top1_pct < ONLINE_THRESHOLD and ai_client is not None:
            bot.edit_message_text(
                chat_id=message.chat.id,
                message_id=wait_msg.message_id,
                text="🔎 Súwret tekserilmekte hám universal bazadan izlenbekte...",
            )
            universal_data, _ = identify_car_universal(image)

            if universal_data:
                if not universal_data.get("is_car", True):
                    bot.edit_message_text(
                        chat_id=message.chat.id,
                        message_id=wait_msg.message_id,
                        text="❌ **Bul mashin emes!**\nSúwrette avtomobil anıqlanbadı. Ótinish, avtomobil súwretin jiberiń.",
                        parse_mode="Markdown",
                    )
                    return

                u_model = universal_data.get("model", top1_name)
                u_conf = float(universal_data.get("confidence", 92.0))
                alts = universal_data.get("alternatives", [])

                reply_text = (
                    f"🚗 **Avtomobil modeli:** {u_model}\n"
                    f"📊 **Oqsawlıq procenti:** {u_conf:.2f}%\n"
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

        if top1_pct < MIN_CAR_THRESHOLD:
            bot.edit_message_text(
                chat_id=message.chat.id,
                message_id=wait_msg.message_id,
                text="❌ **Bul mashin emes!**\nSúwrette avtomobil anıqlanbadı. Ótinish, avtomobil súwretin jiberiń.",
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
    print(f"Bot iske tústi! ({len(class_names)} jergilikli model + universal izlew tayar)")
    bot.infinity_polling(skip_pending=True)
