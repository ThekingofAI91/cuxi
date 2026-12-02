"""
把一份双人对谈脚本做成视频，一条命令出片。

用法：
    python make_video.py episodes/ep01.json                    # 输出到 episodes/ep01.mp4
    python make_video.py episodes/ep01.json --out out/xx.mp4
    python make_video.py episodes/ep01.json --dry-run           # 只出音频和字幕，不合成画面

依赖（装在隔离环境里，不污染项目 venv）：
    edge-tts        语音合成，免费、无需 API Key、无需信用卡
    Pillow          画立绘占位与背景曼陀罗
    imageio-ffmpeg  自带 ffmpeg 二进制，不用另外装

脚本文件格式见 episodes/example.json。
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"

BG_COLOR = "0x14110B"          # 近黑的暖底，比纯黑柔和
SUB_FONT = "Microsoft YaHei"


# ---------------------------------------------------------------- 工具

def probe_duration(path: str) -> float:
    """调 ffmpeg 读媒体时长。imageio-ffmpeg 不带 ffprobe，只能从 stderr 里抠。"""
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True, errors="ignore")
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            stamp = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = stamp.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise RuntimeError(f"读不出时长：{path}")


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    v = value.lstrip("#")
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))


def ass_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def wrap_text(text: str, per_line: int = 24) -> str:
    """字幕折行：先按标点断，断完还超长才硬切。别把「了。」甩到最后一行。"""
    if len(text) <= per_line:
        return text

    parts = re.split(r"(?<=[。！？，；、])", text)
    rows: list[str] = []
    current = ""
    for part in parts:
        if len(current) + len(part) <= per_line:
            current += part
        else:
            if current:
                rows.append(current)
            current = part
    if current:
        rows.append(current)

    final: list[str] = []
    for row in rows:
        while len(row) > per_line:
            final.append(row[:per_line])
            row = row[per_line:]
        if row:
            final.append(row)

    return r"\N".join(final)


def hex_to_ass(value: str) -> str:
    """#RRGGBB -> &H00BBGGRR（ASS 用 BGR 且带 alpha 前缀）"""
    r, g, b = hex_to_rgb(value)
    return f"&H00{b:02X}{g:02X}{r:02X}"


# ---------------------------------------------------------------- 语音

async def synth_line(text: str, speaker: dict, path: str) -> None:
    communicate = edge_tts.Communicate(
        text,
        speaker["voice"],
        rate=speaker.get("rate", "+0%"),
        pitch=speaker.get("pitch", "+0Hz"),
    )
    await communicate.save(path)


async def synth_with_retry(text: str, speaker: dict, path: str, tag: str, retries: int = 4) -> None:
    """
    微软那个免费接口会掐连接，实测连着发几句就 reset 一次。

    所以不并发、不图快：一次一个，句间停 0.5 秒，失败按 1.2/2.4/3.6 秒退避重试。
    宁可慢 30 秒，也别为了快把整条流水线搞成一次性的。
    """
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            await synth_line(text, speaker, path)
            if os.path.getsize(path) > 1024:
                return
            raise RuntimeError("返回的音频是空的")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            wait = 1.2 * (attempt + 1)
            print(f"      {tag} 第 {attempt + 1} 次失败（{type(exc).__name__}），{wait:.1f}s 后重试")
            await asyncio.sleep(wait)
    raise RuntimeError(f"{tag} 合成失败：{last_error}")


async def _synth_all(script: dict, workdir: Path) -> list[dict]:
    speakers = script["speakers"]
    gap = float(script.get("gap", 0.45))
    cues: list[dict] = []
    cursor = 0.0

    for idx, line in enumerate(script["lines"]):
        sp = speakers[line["s"]]
        name = f"line_{idx:03d}.mp3"
        target = str(workdir / name)
        cached = os.path.exists(target) and os.path.getsize(target) > 1024
        if not cached:
            await synth_with_retry(line["t"], sp, target, f"[{idx:02d}]")
        dur = probe_duration(target)
        cues.append({
            "idx": idx,
            "speaker": line["s"],
            "name": sp["name"],
            "text": line["t"],
            "file": name,
            "start": cursor,
            "end": cursor + dur,
        })
        cursor += dur + gap
        print(f"  [{idx:02d}] {sp['name']} {dur:5.2f}s {'复用' if cached else '新合成'}  {line['t'][:24]}")
        await asyncio.sleep(0.5)

    return cues


def synthesize(script: dict, workdir: Path) -> list[dict]:
    """整段合成共用一个事件循环，别每句都新建一个。"""
    return asyncio.run(_synth_all(script, workdir))


def build_audio(cues: list[dict], script: dict, workdir: Path) -> float:
    """句与句之间插静音，拼成一条完整音轨。"""
    gap = float(script.get("gap", 0.45))
    workdir_silence = "silence.mp3"

    subprocess.run(
        [FFMPEG, "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
         "-t", f"{gap:.2f}", "-q:a", "9", "-acodec", "libmp3lame", workdir_silence],
        cwd=workdir, check=True, capture_output=True,
    )

    entries: list[str] = []
    for cue in cues:
        entries.append(f"file '{cue['file']}'")
        entries.append(f"file '{workdir_silence}'")

    with open(workdir / "concat.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(entries) + "\n")

    subprocess.run(
        [FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt",
         "-c", "copy", "voice.mp3"],
        cwd=workdir, check=True, capture_output=True,
    )
    return probe_duration(str(workdir / "voice.mp3"))


# ---------------------------------------------------------------- 画面

def make_portrait(path: Path, tint: str, size: tuple[int, int] = (560, 820)) -> None:
    """没人像素材时画一个剪影占位。有了真立绘就直接替换同名文件。"""
    w, h = size
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = w // 2
    color = hex_to_rgb(tint) + (255,)
    edge = hex_to_rgb(tint)

    draw.polygon([(36, h), (140, h - 420), (420, h - 420), (524, h)], fill=color)
    draw.rectangle([cx - 42, 296, cx + 42, h - 420], fill=color)
    draw.ellipse([cx - 96, 104, cx + 96, 332], fill=color)
    draw.arc([cx - 104, 78, cx + 104, 318], start=188, end=352, fill=edge, width=3)

    img.save(path)


def make_mandala(workdir: Path, size: int = 760, frames: int = 180, fps: int = 30) -> None:
    """
    生成一段无缝循环的同心环动画，代替跑酷视频。

    选它的三个理由：不用素材、没有版权、循环周期可控（第 0 帧和第 frames 帧重合）。
    帧不落盘，直接以 PNG 流灌进 ffmpeg —— 180 张临时图既没必要存，删起来还慢。
    """
    bg = hex_to_rgb("#14110B")
    rings = 8

    proc = subprocess.Popen(
        [FFMPEG, "-y", "-f", "image2pipe", "-framerate", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "mandala.mp4"],
        cwd=workdir, stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None

    try:
        for fi in range(frames):
            t = fi / frames
            img = Image.new("RGB", (size, size), bg)
            draw = ImageDraw.Draw(img)
            cx = cy = size / 2

            for ring in range(rings):
                radius = size * 0.055 + ring * size * 0.058
                count = 10 + ring * 4
                speed = (0.6 if ring % 2 == 0 else -0.9) * (1 + ring * 0.18)
                angle0 = t * 2 * math.pi * speed
                base = 150 - ring * 7
                col = (max(40, base), max(36, base - 10), max(28, base - 22))
                dot = max(3.2, 7.0 - ring * 0.34)
                for k in range(count):
                    a = angle0 + 2 * math.pi * k / count
                    x = cx + radius * math.cos(a)
                    y = cy + radius * math.sin(a)
                    draw.ellipse([x - dot, y - dot, x + dot, y + dot], fill=col)

            pulse = size * 0.042 + size * 0.011 * math.sin(t * 2 * math.pi)
            draw.ellipse([cx - pulse, cy - pulse, cx + pulse, cy + pulse],
                         outline=(150, 138, 118), width=2)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            proc.stdin.write(buf.getvalue())
    finally:
        proc.stdin.close()
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError("背景动画编码失败")


def write_ass(cues: list[dict], script: dict, path: Path, width: int, height: int) -> None:
    speakers = script["speakers"]
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    ]
    for key, sp in speakers.items():
        colour = hex_to_ass(sp.get("tint", "#E0D6C4"))
        lines.append(
            f"Style: {key},{SUB_FONT},46,{colour},{colour},&H00141009,&H90000000,"
            f"0,0,0,0,100,100,0.5,0,1,2.4,0,2,140,140,38,1"
        )

    lines += [
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for cue in cues:
        lines.append(
            f"Dialogue: 0,{ass_time(cue['start'])},{ass_time(cue['end'])},"
            f"{cue['speaker']},,0,0,0,,{wrap_text(cue['text'])}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def compose(workdir: Path, script: dict, duration: float, out_name: str) -> None:
    width, height = script.get("resolution", [1920, 1080])
    portrait_h = int(height * 0.62)
    mandala = int(height * 0.70)
    side = int(width * 0.047)
    top = int(height * 0.17)

    filter_complex = (
        f"[1:v]scale=-1:{portrait_h}[lp];"
        f"[2:v]scale=-1:{portrait_h}[rp];"
        f"[3:v]scale={mandala}:{mandala}[md];"
        f"[0:v][lp]overlay={side}:{top}[bg1];"
        f"[bg1][rp]overlay=W-w-{side}:{top}[bg2];"
        f"[bg2][md]overlay=(W-w)/2:(H-h)/2[bg3];"
        f"[bg3]ass=subs.ass[v]"
    )

    cmd = [
        FFMPEG, "-y",
        "-f", "lavfi", "-i", f"color=c={BG_COLOR}:s={width}x{height}:r=30:d={duration:.2f}",
        "-loop", "1", "-i", "left.png",
        "-loop", "1", "-i", "right.png",
        "-stream_loop", "-1", "-i", "mandala.mp4",
        "-i", "voice.mp3",
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "4:a",
        "-t", f"{duration:.2f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        out_name,
    ]
    subprocess.run(cmd, cwd=workdir, check=True)


# ---------------------------------------------------------------- 主流程

def main() -> int:
    parser = argparse.ArgumentParser(description="把对谈脚本做成视频")
    parser.add_argument("script", help="脚本 JSON 路径")
    parser.add_argument("--out", default=None, help="输出 mp4 路径")
    parser.add_argument("--dry-run", action="store_true", help="只出音频与字幕")
    parser.add_argument("--keep", action="store_true", help="保留中间文件")
    args = parser.parse_args()

    script_path = Path(args.script).resolve()
    script = json.loads(script_path.read_text(encoding="utf-8"))

    out_path = Path(args.out).resolve() if args.out else script_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    workdir = out_path.parent / f"_{out_path.stem}_build"
    workdir.mkdir(parents=True, exist_ok=True)

    keys = list(script["speakers"].keys())
    if len(keys) != 2:
        print("脚本里必须正好两个说话人", file=sys.stderr)
        return 1

    print(f"[1/5] 合成语音：{len(script['lines'])} 句")
    cues = synthesize(script, workdir)

    print("[2/5] 拼接音轨")
    duration = build_audio(cues, script, workdir)
    print(f"      总时长 {duration:.1f}s")

    print("[3/5] 准备立绘")
    left_key, right_key = keys
    for key, filename in ((left_key, "left.png"), (right_key, "right.png")):
        sp = script["speakers"][key]
        target = workdir / filename
        portrait = sp.get("portrait")
        if portrait:
            src = (script_path.parent / portrait).resolve()
            if src.exists():
                shutil.copy2(src, target)
                print(f"      {sp['name']}：用自带立绘 {src.name}")
                continue
        make_portrait(target, sp.get("tint", "#D8CBB0"))
        print(f"      {sp['name']}：占位剪影（把立绘放到 {portrait or '同名路径'} 即可替换）")

    print("[4/5] 生成背景动画")
    make_mandala(workdir)

    width, height = script.get("resolution", [1920, 1080])
    write_ass(cues, script, workdir / "subs.ass", width, height)

    if args.dry_run:
        shutil.copy2(workdir / "voice.mp3", out_path.with_suffix(".mp3"))
        print(f"dry-run 完成：{out_path.with_suffix('.mp3')}")
        return 0

    print("[5/5] 合成画面")
    compose(workdir, script, duration, "episode.mp4")
    shutil.copy2(workdir / "episode.mp4", out_path)

    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)

    print(f"完成：{out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
