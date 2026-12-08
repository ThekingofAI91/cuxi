"""
画面版式的唯一真相。

改版式只改这个文件。make_video.py 逐帧调 build_base + draw_frame，
自己编码成视频，不再用 ffmpeg 的 overlay 拼图。

为什么换掉拼贴式合成：三块等距平铺、同高、同注意力，看起来永远像 PPT。
要做出「节目感」得有信息层（栏目名、集数）、有层次（投影、暗角）、
有主次（照片重、中间轻、字幕托底），这些用 ffmpeg 滤镜串不起来。

性能：静态部分（背景、照片、人名、暗角）只在 build_base 里算一次，
每帧只重画中间的动态环和字幕，1080p 下每帧约 40~60ms。

用法：
    python frame_design.py out.png          # 出一张静态帧预览
"""

from __future__ import annotations

import math
import re
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

W, H = 1920, 1080

SERIF = r"C:\Windows\Fonts\NotoSerifSC-VF.ttf"
SANS = r"C:\Windows\Fonts\NotoSansSC-VF.ttf"
FALLBACK = r"C:\Windows\Fonts\msyh.ttc"

BG_CENTER = (24, 20, 15)
BG_EDGE = (9, 8, 10)          # 微微偏冷，暖色照片才会跳出来
LINE = (37, 32, 25)
INK_MAIN = (237, 227, 206)
INK_SUB = (152, 138, 116)
INK_FAINT = (108, 98, 82)
NAME_TINT = (198, 181, 150)

PW, PH = 480, 640
PL_X, PR_X, P_Y = 116, 1324, 124

MID_CX, MID_CY = 960, 430
MID_R = 206


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.truetype(FALLBACK, size)


def vignette_layer(blur: int = 150, floor: int = 204) -> Image.Image:
    layer = Image.new("L", (W, H), 0)
    ImageDraw.Draw(layer).ellipse(
        [-int(W * 0.16), -int(H * 0.22), int(W * 1.16), int(H * 1.22)], fill=255
    )
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return layer.point(lambda v: floor + int(v * (255 - floor) / 255))


def radial_background() -> Image.Image:
    """中心微亮、四周沉黑。纯色底会把整片画面压平，撑不住中间那块动态。"""
    grad = Image.radial_gradient("L")
    grad = grad.resize((int(W * 1.7), int(H * 1.7)), Image.BICUBIC)
    left = (grad.width - W) // 2
    top = int((grad.height - H) * 0.42)
    grad = grad.crop((left, top, left + W, top + H))
    grad = grad.filter(ImageFilter.GaussianBlur(50))
    grad = ImageOps.invert(grad)
    return ImageOps.colorize(grad, black=BG_EDGE, white=BG_CENTER).convert("RGB")


def paste_photo(canvas: Image.Image, photo_path: str, x: int, y: int) -> None:
    photo = Image.open(photo_path).convert("RGBA").resize((PW, PH), Image.LANCZOS)

    # 投影是让照片从背景里「站起来」最有效的手段，比描边强得多
    shadow = Image.new("RGBA", (PW + 140, PH + 140), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [70, 70, 70 + PW, 70 + PH], radius=26, fill=(0, 0, 0, 170)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(20))
    canvas.paste(shadow, (x - 70, y - 70 + 24), shadow)

    canvas.paste(photo, (x, y), photo)


def build_base(photos: dict, episode: str) -> Image.Image:
    """静态底图：背景、顶部信息条、两张照片、人名、暗角。整片视频只算一次。"""
    canvas = radial_background().convert("RGBA")

    draw = ImageDraw.Draw(canvas)

    f_brand = load_font(SERIF, 27)
    f_small = load_font(SANS, 15)
    draw.text((PL_X, 34), "促膝", font=f_brand, fill=INK_SUB)
    brand_w = draw.textlength("促膝", font=f_brand)
    draw.text((PL_X + brand_w + 14, 44), "思想对谈", font=f_small, fill=INK_FAINT)

    ep_w = draw.textlength(episode, font=f_small)
    draw.text((W - PL_X - ep_w, 44), episode, font=f_small, fill=INK_FAINT)
    draw.line([(PL_X, 88), (W - PL_X, 88)], fill=LINE, width=1)

    paste_photo(canvas, photos["left"], PL_X, P_Y)
    paste_photo(canvas, photos["right"], PR_X, P_Y)

    f_name = load_font(SERIF, 31)
    f_latin = load_font(SANS, 13)
    for cx, name, latin in (
        (PL_X + PW // 2, "荣格", "C . G .   J U N G"),
        (PR_X + PW // 2, "弗洛伊德", "S .   F R E U D"),
    ):
        nw = draw.textlength(name, font=f_name)
        draw.text((cx - nw / 2, 800), name, font=f_name, fill=NAME_TINT)
        lw = draw.textlength(latin, font=f_latin)
        draw.text((cx - lw / 2, 848), latin, font=f_latin, fill=INK_FAINT)

    rgb = canvas.convert("RGB")
    vig = vignette_layer()
    return ImageChops.multiply(rgb, Image.merge("RGB", (vig, vig, vig))).convert("RGBA")


def draw_clock(canvas: Image.Image, phase: float, level: float) -> None:
    """
    中间那块：外圈一个随声音起伏的圆，内圈两层慢速反向旋转的点。

    原来那版同心环是死的，像显像管测试图。跟音频绑在一起之后，
    观众不会盯着看，但余光里它在呼吸，画面就不是静止的。
    """
    span = MID_R * 3
    layer = Image.new("RGBA", (span, span), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    ox = oy = span // 2

    # 外圈：半径随音量变化
    ring_r = MID_R * (0.80 + 0.10 * level)
    draw.ellipse(
        [ox - ring_r, oy - ring_r, ox + ring_r, oy + ring_r],
        outline=(170, 154, 126, 42), width=1,
    )

    for base, dots, speed, alpha in (
        (0.70, 44, 0.55, 78),
        (0.54, 30, -0.82, 104),
    ):
        r = MID_R * base
        angle0 = phase * speed * 2 * math.pi
        size = 3.0 if dots == 44 else 3.6
        for k in range(dots):
            a = angle0 + 2 * math.pi * k / dots
            x = ox + r * math.cos(a)
            y = oy + r * math.sin(a)
            draw.ellipse([x - size, y - size, x + size, y + size],
                         fill=(200, 183, 152, alpha))

    core = 6.0 + 4.0 * level
    draw.ellipse([ox - core, oy - core, ox + core, oy + core],
                 fill=(242, 230, 200, 200))

    layer = layer.filter(ImageFilter.GaussianBlur(0.5))
    canvas.paste(layer, (MID_CX - span // 2, MID_CY - span // 2), layer)


def wrap_subtitle(text: str, per_line: int = 26) -> list[str]:
    """按标点断行。硬切会把「了。」甩到单独一行，很难看。"""
    if len(text) <= per_line:
        return [text]
    parts = re.split(r"(?<=[。！？，；、])", text)
    rows: list[str] = []
    cur = ""
    for part in parts:
        if len(cur) + len(part) <= per_line:
            cur += part
        else:
            if cur:
                rows.append(cur)
            cur = part
    if cur:
        rows.append(cur)

    final: list[str] = []
    for row in rows:
        while len(row) > per_line:
            final.append(row[:per_line])
            row = row[per_line:]
        if row:
            final.append(row)
    return final or [text]


def draw_subtitle(canvas: Image.Image, text: str, speaker_name: str,
                  accent: tuple[int, int, int]) -> None:
    if not text:
        return
    draw = ImageDraw.Draw(canvas)
    f_sub = load_font(SANS, 34)

    lines = wrap_subtitle(text)
    line_h = 52
    top = 940 - (len(lines) - 1) * line_h

    for i, line in enumerate(lines):
        tw = draw.textlength(line, font=f_sub)
        x = (W - tw) / 2
        y = top + i * line_h
        draw.text((x + 1, y + 2), line, font=f_sub, fill=(0, 0, 0, 140))
        draw.text((x, y), line, font=f_sub, fill=accent)


def draw_frame(base: Image.Image, phase: float, level: float,
               subtitle: str = "", speaker_name: str = "",
               accent: tuple[int, int, int] = NAME_TINT) -> Image.Image:
    canvas = base.copy()
    draw_clock(canvas, phase, level)
    draw_subtitle(canvas, subtitle, speaker_name, accent)
    return canvas


if __name__ == "__main__":
    here = r"C:\Users\liu\Desktop\Multi-Agent-RAG-Academic-Assistant\scripts\video_pipeline"
    base = build_base(
        {"left": here + r"\photos\jung.png", "right": here + r"\photos\freud.png"},
        "EP. 01",
    )
    frame = draw_frame(
        base, 0.13, 0.55,
        "那是哀悼没有完成。她在拒绝承认，那个人已经走了。",
        "弗洛伊德", (203, 168, 124),
    )
    out = sys.argv[1] if len(sys.argv) > 1 else "frame_test.png"
    frame.convert("RGB").save(out)
    print("saved", out, frame.size)
