# Avtomobil modellarini klassifikatsiya qiluvchi Telegram Bot

Ushbu loyiha **CUHK CompCars** ma'lumotlar to'plami (1 710 ta avtomobil modeli) asosida **ConvNeXt-Tiny** arxitekturasi yordamida o'qitilgan neyron tarmoq hamda universal Vision API asosida ishlaydi.

## Imkoniyatlari
- Rasmda avtomobil bor-yo'qligini aniqlash (`SSDLite320 MobileNetV3`) — mashina bo'lmagan rasmlarni avtomatik ajratadi.
- 1 710 ta jahon avtomobil modellari ichidan markasi, modeli va o'xshashlik foizini aniqlash (`ConvNeXt-Tiny` + TTA).
- Bazada mavjud bo'lmagan yangi (2016–2026) va mahalliy modellarni universal baza orqali aniqlash.