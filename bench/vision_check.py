#!/usr/bin/env python3
"""vision_check.py PORT: draw a test image (text + coloured shapes), ask the model what it shows, check the answer."""
import base64, io, json, sys, time, urllib.request
from PIL import Image, ImageDraw, ImageFont
B = f"http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else 18020}/v1"
MODEL = json.load(urllib.request.urlopen(f"{B}/models"))["data"][0]["id"]
img = Image.new("RGB", (640, 400), "white"); d = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
except OSError:
    font = ImageFont.load_default(size=44)
d.text((40, 30), "INVOICE 7319", fill="black", font=font)
d.rectangle((40, 150, 220, 330), fill="red"); d.ellipse((300, 150, 480, 330), fill="blue")
buf = io.BytesIO(); img.save(buf, "PNG"); b64 = base64.b64encode(buf.getvalue()).decode()
body = {"model": MODEL, "max_tokens": 300, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "What number is written in the image, and what are the colour and shape of the two figures (left and right)? Answer in one line."}]}]}
t = time.time()
try:
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"{B}/chat/completions", data=json.dumps(body).encode(),
                                                                headers={"Content-Type": "application/json"}), timeout=300))
    a = r["choices"][0]["message"]["content"] or ""
    ok = "7319" in a and "red" in a.lower() and "blue" in a.lower()
    print(f"VISION {'PASS' if ok else 'FAIL'} in {time.time()-t:.1f}s, prompt {r['usage']['prompt_tokens']} tokens: {a.strip()[:200]!r}")
except Exception as e:  # noqa: BLE001
    print(f"VISION ERROR {type(e).__name__}: {str(e)[:300]}")
