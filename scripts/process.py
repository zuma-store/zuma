# Меняет фон у фото товаров ZUMA: обувь вырезается нейросетью ISNet и ставится на единый фон.
# Берёт товары из products.json; для каждого, у кого есть photos/original/<photo>.jpg,
# но ещё нет photos/<photo>.jpg, делает готовое фото 1200x1200.
# rect [x0,y0,x1,y1] в товаре — рамка вокруг обуви на исходном фото (необязательно: без неё
# обувь ищет детектор YOLOv8 Open Images V7, если установлен ultralytics; иначе берётся весь кадр).
# Модель: переменная MODEL или C:\MemPalace\tools\models\isnet-general-use.onnx.
# Запуск: python scripts/process.py [--force имя ...]
import json, os, sys
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("MODEL", r"C:\MemPalace\tools\models\isnet-general-use.onnx")
BG = (244, 241, 238)  # единый фон #f4f1ee
SIZE = 1200

_sess = None
def sess():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    return _sess

def mask_of(img):
    s = sess()
    x = np.asarray(img.convert("RGB").resize((1024, 1024), Image.LANCZOS), np.float32)
    x = x / max(x.max(), 1e-6) - 0.5
    pred = s.run(None, {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
    pred = (pred - pred.min()) / max(pred.max() - pred.min(), 1e-6)
    return np.asarray(Image.fromarray((pred * 255).astype(np.uint8)).resize(img.size, Image.LANCZOS), np.float32) / 255

FOOT = {"Boot", "Footwear", "High heels", "Sandal"}  # классы обуви в Open Images V7
_yolo = None
def detect(img):
    """Ищет обувь детектором YOLOv8 (Open Images V7); возвращает рамку с запасом или None."""
    global _yolo
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    if _yolo is None:
        _yolo = YOLO(os.environ.get("YOLO", "yolov8m-oiv7.pt"))
    r = _yolo.predict(img, conf=0.15, verbose=False)[0]
    found = [(float(b.conf), b.xyxy[0].tolist()) for b in r.boxes if r.names[int(b.cls)] in FOOT]
    if not found:
        return None
    top = max(c for c, _ in found)
    sel = [xy for c, xy in found if c >= top * 0.5]  # пара туфель — объединяем рамки
    x0, y0 = min(b[0] for b in sel), min(b[1] for b in sel)
    x1, y1 = max(b[2] for b in sel), max(b[3] for b in sel)
    px, py = (x1 - x0) * 0.06, (y1 - y0) * 0.06
    W, H = img.size
    print(f"  найдена обувь (уверенность {top:.2f}):", [round(v) for v in (x0, y0, x1, y1)])
    return (max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py))

def keep_main(m):
    """Оставляет крупнейший кусок маски (и куски не меньше 15% от него) — отсекает вазы, цветы и т.п."""
    try:
        from scipy import ndimage
    except ImportError:
        return m
    lab, n = ndimage.label(m > 0.5)
    if n < 2:
        return m
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= sizes.max() * 0.15]
    grown = ndimage.binary_dilation(np.isin(lab, keep), iterations=6)
    return m * grown

def cut(src, rect, out):
    src = ImageOps.exif_transpose(src).convert("RGB")
    W, H = src.size
    if not rect:
        rect = detect(src)  # рамки нет — ищем обувь сами
    if rect:
        x0, y0, x1, y1 = [int(v) for v in rect]
        rect = (max(0, x0), max(0, y0), min(W, x1), min(H, y1))
    else:
        rect = (0, 0, W, H)
    part = src.crop(rect)
    m = mask_of(part)
    m[m < 0.08] = 0
    if rect == (0, 0, W, H):
        m = keep_main(m)
    # просветы (петли ремешков): светлые малонасыщенные участки шире ~13 px внутри маски — это фон
    a = np.asarray(part, np.float32)
    light = ((a.mean(2) > 165) & (a.max(2) - a.min(2) < 60) & (m > 0)).astype(np.uint8) * 255
    hole = Image.fromarray(light).filter(ImageFilter.MinFilter(13)).filter(ImageFilter.MaxFilter(17))
    m = m * (1 - np.asarray(hole.filter(ImageFilter.GaussianBlur(2)), np.float32) / 255)

    ys, xs = np.where(m > 0.5)
    if not len(xs):
        raise RuntimeError("обувь на фото не найдена")
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    shoe = part.crop(box)
    alpha = Image.fromarray((m * 255).astype(np.uint8)).crop(box)
    cw, ch = shoe.size
    k = min(SIZE * 0.80 / cw, SIZE * 0.62 / ch)
    nw, nh = round(cw * k), round(ch * k)
    shoe, alpha = shoe.resize((nw, nh), Image.LANCZOS), alpha.resize((nw, nh), Image.LANCZOS)

    canvas = Image.new("RGB", (SIZE, SIZE), BG)
    ox, oy = (SIZE - nw) // 2, round(SIZE * 0.78) - nh  # подошва на 78% высоты
    sh = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(sh).ellipse((SIZE // 2 - nw * 0.45, oy + nh - 18, SIZE // 2 + nw * 0.45, oy + nh + 22), fill=80)
    canvas = Image.composite(Image.new("RGB", (SIZE, SIZE), (120, 110, 104)), canvas, sh.filter(ImageFilter.GaussianBlur(22)))
    canvas.paste(shoe, (ox, oy), alpha)
    canvas.save(out, quality=88, optimize=True)

def main(argv):
    force = set(argv[argv.index("--force") + 1:]) if "--force" in argv else set()
    with open(os.path.join(ROOT, "products.json"), encoding="utf-8") as f:
        items = json.load(f)
    done = 0
    for p in items:
        name = p.get("photo")
        if not name:
            continue
        src = os.path.join(ROOT, "photos", "original", name + ".jpg")
        out = os.path.join(ROOT, "photos", name + ".jpg")
        if not os.path.exists(src) or (os.path.exists(out) and name not in force):
            continue
        try:
            cut(Image.open(src), p.get("rect"), out)
            done += 1
            print("готово:", name)
        except Exception as e:
            print("ошибка:", name, e)
    print("обработано фото:", done)

if __name__ == "__main__":
    main(sys.argv[1:])
