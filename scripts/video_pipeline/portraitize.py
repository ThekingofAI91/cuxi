"""
把历史照片处理成统一的立绘卡片。

为什么不用 AI 生成：荣格和弗洛伊德是真实历史人物，AI 画的「像但不是」，
观众一眼能挑出毛病。用公有领域原照处理，百分之百是本人，而且照片本身
就在说「这不是编的」。

为什么不抠图：这两张是摄影棚人像，背景是打光的渐变，亮度不均，
洪水填充只能啃掉边角，硬抠会在头发和肩膀留下锯齿。既然抠不干净，
就干脆承认它是照片——圆角、羽化、暗角、颗粒，做成「档案照片」的样子。
观众读到的是「两个真实存在过的人在对话」，而不是「两个抠坏的纸片人」。

用法：
    python portraitize.py photos/freud_raw.jpg photos/freud.png
    python portraitize.py photos/jung_raw.jpg photos/jung.png
"""

from __future__ import annotations

import sys

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

INK = "#2E2618"                # 暗部
PAPER = "#F0E4C6"              # 亮部
TARGET = (1024, 1365)          # 3:4 竖版
RADIUS = 26                    # 圆角半径


def crop_portrait(img: Image.Image) -> Image.Image:
    """按 3:4 从顶部裁，保证两张照片里人物的头顶位置一致。"""
    w, h = img.size
    target_h = int(w * 4 / 3)
    if target_h <= h:
        return img.crop((0, 0, w, target_h))
    target_w = int(h * 3 / 4)
    left = (w - target_w) // 2
    return img.crop((left, 0, left + target_w, h))


def card_mask(size: tuple[int, int]) -> Image.Image:
    """圆角加一点羽化，让边界看起来是「贴上去的照片」而不是「切出来的图」。"""
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, size[0] - 1, size[1] - 1], radius=RADIUS, fill=255
    )
    return mask.filter(ImageFilter.GaussianBlur(2.5))


def vignette(size: tuple[int, int], blur: int = 130) -> Image.Image:
    """暗角：四角压到 0.46，中心保持不动。老照片的自然特征，也压住卡片边缘。"""
    w, h = size
    layer = Image.new("L", size, 0)
    ImageDraw.Draw(layer).ellipse(
        [-int(w * 0.34), -int(h * 0.30), int(w * 1.34), int(h * 1.30)], fill=255
    )
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return layer.point(lambda v: 118 + int(v * 0.54))


def portraitize(src: str, dst: str, gamma: float = 1.28) -> None:
    img = Image.open(src).convert("RGB")
    img = crop_portrait(img).resize(TARGET, Image.LANCZOS)

    gray = ImageOps.autocontrast(img.convert("L"), cutoff=1)

    # gamma 略大于 1 是压暗中间调：背景那层灰沉下去，脸和白衬衫才立得住
    lut = [min(255, int((i / 255) ** gamma * 255)) for i in range(256)]
    gray = gray.point(lut)

    # 颗粒加在灰度层上，会被后面的双色调映射成同一色系，不会脏
    # effect_noise 是均值 128 的高斯噪声，offset -128 只留波动
    gray = ImageChops.add(gray, Image.effect_noise(TARGET, 12), 1.0, -128)

    tinted = ImageOps.colorize(gray, black=INK, white=PAPER).convert("RGB")

    # 暗角乘在像素上、不参与 alpha，边缘才不会变成半透明的灰
    factor = vignette(TARGET)
    tinted = ImageChops.multiply(tinted, Image.merge("RGB", (factor, factor, factor)))

    out = tinted.convert("RGBA")
    out.putalpha(card_mask(TARGET))
    out.save(dst)
    print(f"{dst}  {out.size[0]}x{out.size[1]}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    portraitize(sys.argv[1], sys.argv[2])
